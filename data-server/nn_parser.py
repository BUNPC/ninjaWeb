# import numpy as np
from tokenize import endpats

import nn_shared_memory
import array
import numpy as np
import struct
import parameter_parser
import math
import math_utils as mu
import matplotlib.cm as cm
import time
import os
import datetime
import glob
from scipy.io import loadmat, savemat
from get_extinctions import get_extinctions

# Optional LSL (Lab Streaming Layer) integration for frame synchronization.
# Only import the functions here; the outlet itself is created later, inside
# parserLoop, because this module is imported in the parent process while the
# parser runs in a forked child (liblsl's networking threads are not fork-safe).
try:
    from ninjanirs_lsl_sender import send_frame_count, init_outlet
    LSL_AVAILABLE = True
    print("LSL frame count sender module loaded")
except ImportError as e:
    LSL_AVAILABLE = False
    print(f"LSL not available (pylsl not installed). Frame sync disabled. Error: {e}")
except Exception as e:
    LSL_AVAILABLE = False
    print(f"LSL import failed: {e}")

# Optional LSL data stream (transport test 1b) -- separate module, leaves the
# frame-count sender above untouched. The outlet is created lazily on the first
# send, inside the forked parser child (liblsl is not fork-safe).
try:
    from ninjanirs_lsl_data_sender import send_frame_data
    LSL_DATA_AVAILABLE = True
    print("LSL data sender module loaded")
except Exception as e:
    LSL_DATA_AVAILABLE = False
    print(f"LSL data sender not available: {e}")

def parserLoop(queue):

    # Create the LSL outlet INSIDE this (forked) child process. liblsl's
    # networking threads do not survive a fork, so an outlet created at import
    # time in the parent would be discoverable but never deliver any samples.
    if LSL_AVAILABLE:
        try:
            init_outlet()
            print("LSL outlet created in parser process")
        except Exception as e:
            print(f"Failed to create LSL outlet in parser process: {e}")

    acq_params = parameter_parser.ParameterParser()
    ml_length = len(np.where(acq_params.meas_list[:, 3] == 1)[0])
    n_srcs = acq_params.probe['SD']['nSrcs'][0][0][0][0]
    n_dets = acq_params.probe['SD']['nDets'][0][0][0][0]
    sm = nn_shared_memory.NNSharedMemory(main=False, parser=True, ml_length=ml_length, n_srcs=n_srcs, n_dets=n_dets)
    queue.put(acq_params)
    raw_bytes_packet = np.array([], dtype=np.uint8)
    have_packet_length = False
    tt = 0
    previous_time = time.time()

    # Get wavelengths from probe configuration
    wavelengths = acq_params.probe['SD']['Lambda'][0][0][0]  # Array of wavelengths in nm
    print(f"Wavelengths: {wavelengths} nm")
    
    # Get extinction coefficients for the wavelengths
    ext_coeff, citation = get_extinctions(wavelengths, which_spectrum=0)
    # ext_coeff shape: (n_wavelengths, 5) where columns are [HbO, Hb, H2O, lipid, aa3]
    epsilon_hbo = ext_coeff[:, 0]  # HbO extinction coefficients for each wavelength
    epsilon_hb = ext_coeff[:, 1]   # Hb extinction coefficients for each wavelength
    print(f"Extinction coefficients loaded:")
    print(f"  HbO: {epsilon_hbo}")
    print(f"  Hb: {epsilon_hb}")
    
    # Create extinction coefficient matrix for inversion
    # [ΔC_HbO, ΔC_Hb] = inv([[ε_HbO_λ1, ε_Hb_λ1], [ε_HbO_λ2, ε_Hb_λ2]]) * [ΔOD_λ1, ΔOD_λ2]
    ext_matrix = np.array([[epsilon_hbo[0], epsilon_hb[0]],
                           [epsilon_hbo[1], epsilon_hb[1]]])
    ext_matrix_inv = np.linalg.inv(ext_matrix)
    print(f"Extinction matrix inverse calculated")
    
    # Path length and DPF will be read from shared memory (updated by UI)
    # Default values are set in nn_shared_memory.py: path_length=1.0 cm, dpf=1.0
    
    # Initialize EMA buffer for low-pass filter (one float per channel)
    # Access as numpy array for easier manipulation
    shared_arr_ema_lp = np.ndarray(ml_length, dtype=np.float32, buffer=sm.ema_lp_buffer.buf)
    shared_arr_ema_lp[:] = 0.0  # Initialize to zero
    print(f"Low-pass filter EMA buffer initialized ({ml_length} channels)")
    
    # Initialize EMA buffer for high-pass filter (captures slow drift)
    shared_arr_ema_hp = np.ndarray(ml_length, dtype=np.float32, buffer=sm.ema_hp_buffer.buf)
    shared_arr_ema_hp[:] = 0.0  # Initialize to zero
    print(f"High-pass filter EMA buffer initialized ({ml_length} channels)")

    # initialise variables
    opt_power_level = []
    dark_sig = []
    src_module_groups = []
    src_power_low_high = []
    data_power = []
    n_samples = 0
    frame_count = 0  # Frame counter for LSL synchronization
    while not sm.status_shm.buf[sm.STATUS_SHM_IDX['shutdown']]:
        if sm.status_shm.buf[sm.STATUS_SHM_IDX['intensity_ramp']]:
            # Intensity-ramp characterization: sweep source power levels,
            # collecting per-channel mean/std at each level. Self-contained;
            # clears the intensity_ramp flag when finished (or on error).
            run_intensity_ramp(sm, acq_params)
            continue
        if not sm.getStatus('power_calib'):
            # current_time = time.time()
            # elapsed_time = time.time() - previous_time
            # previous_time = current_time
            # print(f"Elapsed time before packet length: {elapsed_time:.4f} seconds")
            if sm.getStatus('raw_rbuf_wr_idx') != sm.getStatus('raw_rbuf_rd_idx'):

                if not have_packet_length:
                    packet_length = get_packet_length(sm)
                    have_packet_length = True
                # get raw data from n states
                # current_time = time.time()
                # elapsed_time = time.time() - previous_time
                # previous_time = current_time
                # print(f"Elapsed time: {elapsed_time:.4f} seconds")
                si = sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']]%sm.RAW_RBUF_SLOTS * sm.RAW_RBUF_SLOT_SIZE
                # se = si + sm.RAW_RBUF_SLOT_SIZE
                se = si + packet_length
                buf = array.array('B', sm.raw_rbuf.buf[si:se])
                sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] + 1) % sm.RAW_RBUF_SLOTS
                raw_bytes = np.frombuffer(buf, dtype=np.uint8)
                # print('raw_bytes[1]=', raw_bytes[1])
                if raw_bytes[1] == 0 and len(raw_bytes_packet) != 0:
                    # parse the data
                    # current_time = time.time()
                    # elapsed_time = time.time()-previous_time
                    # previous_time = current_time
                    # print(f"Elapsed time: {elapsed_time:.4f} seconds")
                    n_states = len(np.where(acq_params.srcram[0, :, 31] == 0)[0])+1
                    dt = n_states / 800
                    tt = tt+dt
                    n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                    n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
                    data_ml, data_dark, data_organized_by_state, imu_data = bytes_to_timeseries(raw_bytes_packet, acq_params.srcram, acq_params.mapped_indices, acq_params.meas_list, n_detb_active, bool(sm.SYS_STATUS.buf[5]), bool(sm.SYS_STATUS.buf[4]), packet_length, n_imu_boards)
                    
                    # Send frame count to LSL for synchronization with other devices
                    if LSL_AVAILABLE:
                        try:
                            send_frame_count(frame_count)
                        except Exception as e:
                            print(f"ERROR sending frame count to LSL: {e}")
                    # Stream full parsed data over LSL -- only when the webpage
                    # checkbox is on (send_lsl_data). The frame-count send above is
                    # unconditional. Same frame_count, so ch1 lines up with the marker.
                    if LSL_DATA_AVAILABLE and sm.status_shm.buf[sm.STATUS_SHM_IDX['send_lsl_data']]:
                        try:
                            send_frame_data(frame_count, data_ml, nominal_srate=1.0 / dt)
                        except Exception as e:
                            print(f"ERROR sending frame data to LSL: {e}")
                    frame_count += 1

                    # imu_data can be None if no IMU boards are present or data not available
                    if imu_data is None:
                        # No IMU available — set accelerometer value to NaN and skip IMU processing
                        acc_val = float('nan')
                    else:
                        # Safe print of a representative IMU value (guard against exceptions)
                        try:
                            print('imu_data', np.nanmax(4*imu_data[0,0,4,:]/(pow(2,15)-1)))
                        except Exception as _e:
                            # If something goes wrong computing a max, ignore and continue
                            pass

                        imu_idx = struct.unpack('H', sm.plot_imu_idx.buf[:2])[0]

                        # If IMU selection is "None" (imu_idx == 255) or out-of-range, set NaN
                        if imu_idx == 255 or imu_idx < 0 or imu_idx >= imu_data.shape[1]:
                            acc_val = float('nan')
                        else:
                            # Calculate accelerometer magnitude from X, Y, Z components
                            # Get raw accelerometer data (without scaling first)
                            acc_x_data = imu_data[0, imu_idx, 4, :]  # Accelerometer X
                            acc_y_data = imu_data[0, imu_idx, 5, :]  # Accelerometer Y
                            acc_z_data = imu_data[0, imu_idx, 6, :]  # Accelerometer Z

                            # Find first non-NaN value across all three axes
                            valid_mask = ~(np.isnan(acc_x_data) | np.isnan(acc_y_data) | np.isnan(acc_z_data))

                            if np.any(valid_mask):
                                first_valid_idx = np.where(valid_mask)[0][0]
                                # Apply scaling only to the specific values we need
                                acc_x = 4*acc_x_data[first_valid_idx]/(pow(2,15)-1)
                                acc_y = 4*acc_y_data[first_valid_idx]/(pow(2,15)-1)
                                acc_z = 4*acc_z_data[first_valid_idx]/(pow(2,15)-1)

                                # Calculate magnitude: sqrt(x² + y² + z²)
                                acc_val = float(np.sqrt(acc_x**2 + acc_y**2 + acc_z**2))
                            else:
                                acc_val = float('nan')  # No valid data available
                    current_time = time.time()
                    elapsed_time = time.time()-previous_time
                    previous_time = current_time
                    # print(f"Elapsed time after parsing data: {elapsed_time:.4f} seconds")
                    # example parse of aux
                    aux_val = float(sum([buf[5+ib]*256**ib for ib in range(3)]) * 3.3/(237)/4095)
                    si = sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_wr_idx']]
                    ml_idx = struct.unpack('H', sm.plot_ml_idx.buf[:2])[0]
                    selected_wavelenth = struct.unpack('H', sm.plot_wavelength.buf[:2])[0]
                    if n_samples == 0:
                        # data_ml_mean = np.nanmean(data_ml, axis=0, keepdims=True)
                        data_ml_mean = data_ml[-1:,:]
                        data_ml_mean = np.nan_to_num(data_ml_mean, nan=0.1)
                    else:
                        # Calculate baseline alpha from cutoff frequency
                        baseline_cutoff = struct.unpack('f', sm.baseline_cutoff_freq.buf[:4])[0]
                        fs = 1.0 / dt  # Sampling rate
                        if baseline_cutoff > 0:
                            alpha_baseline = 1.0 - math.exp(-2.0 * math.pi * baseline_cutoff / fs)
                        else:
                            alpha_baseline = 0.0
                        
                        # Update baseline with calculated alpha
                        non_nan_mask = ~np.isnan(data_ml)
                        data_ml_mean[non_nan_mask] = (1.0 - alpha_baseline) * data_ml_mean[non_nan_mask] + alpha_baseline * data_ml[non_nan_mask]
                    n_samples = n_samples+1
                    if selected_wavelenth == 2:
                        ml_idx = ml_idx+ml_length
                    sig_val = float(data_ml[:,ml_idx][0])
                    sig_mean = float(data_ml_mean[:,ml_idx][0])
                    
                    # Get the base ml_idx for EMA buffer indexing
                    base_ml_idx = ml_idx if selected_wavelenth == 1 else ml_idx - ml_length
                    
                    # Get display mode from shared memory
                    display_mode = struct.unpack('H', sm.plot_display_mode.buf[:2])[0]
                    
                    # Calculate the appropriate value based on display mode
                    if display_mode == 0:  # Raw Signal
                        display_value = sig_val
                    elif display_mode == 1:  # Delta OD
                        # Calculate Delta OD first
                        if sig_mean > 0:
                            delta_od = -np.log(sig_val/sig_mean)
                            delta_od_value = float(delta_od.item())
                        else:
                            delta_od_value = 0.0
                        
                        # Apply filters to Delta OD (not raw signal)
                        # Calculate sampling frequency from dt
                        fs = 1.0 / dt  # Sampling rate in Hz (800/n_states)
                        
                        # Check filter enable flags
                        hp_filter_enabled = sm.hp_filter_enable.buf[0] != 0
                        lp_filter_enabled = sm.lp_filter_enable.buf[0] != 0
                        
                        # Start with unfiltered Delta OD
                        filtered_delta_od = delta_od_value
                        
                        # Apply high-pass filter if enabled (removes slow drift from Delta OD)
                        if hp_filter_enabled:
                            hp_cutoff = struct.unpack('f', sm.hp_cutoff_freq.buf[:4])[0]
                            
                            if hp_cutoff > 0:
                                alpha_hp = 1.0 - math.exp(-2.0 * math.pi * hp_cutoff / fs)
                            else:
                                alpha_hp = 0.0
                            
                            # Initialize EMA if first sample
                            if shared_arr_ema_hp[base_ml_idx] == 0.0 and n_samples == 0:
                                shared_arr_ema_hp[base_ml_idx] = delta_od_value
                            
                            # Update slow EMA (captures low-frequency drift in Delta OD)
                            shared_arr_ema_hp[base_ml_idx] = alpha_hp * delta_od_value + (1.0 - alpha_hp) * shared_arr_ema_hp[base_ml_idx]
                            
                            # High-pass: subtract the slow drift from Delta OD
                            filtered_delta_od = delta_od_value - shared_arr_ema_hp[base_ml_idx]
                        
                        # Apply low-pass filter if enabled (smooths Delta OD)
                        if lp_filter_enabled:
                            lp_cutoff = struct.unpack('f', sm.lp_cutoff_freq.buf[:4])[0]
                            
                            if lp_cutoff > 0:
                                alpha_lp = 1.0 - math.exp(-2.0 * math.pi * lp_cutoff / fs)
                            else:
                                alpha_lp = 0.0
                            
                            # Initialize EMA if first sample
                            if shared_arr_ema_lp[base_ml_idx] == 0.0 and n_samples == 0:
                                shared_arr_ema_lp[base_ml_idx] = filtered_delta_od
                            
                            # Apply EMA to Delta OD (may already be HP filtered)
                            shared_arr_ema_lp[base_ml_idx] = alpha_lp * filtered_delta_od + (1.0 - alpha_lp) * shared_arr_ema_lp[base_ml_idx]
                            
                            # Use smoothed Delta OD
                            filtered_delta_od = shared_arr_ema_lp[base_ml_idx]
                        
                        display_value = filtered_delta_od
                    elif display_mode in [2, 3]:  # HbO or Hb
                        try:
                            # Get the base ml_idx (without wavelength offset)
                            base_ml_idx = ml_idx if selected_wavelenth == 1 else ml_idx - ml_length
                            
                            # Get values for both wavelengths
                            sig_val_wl1 = float(data_ml[:, base_ml_idx][0])
                            sig_mean_wl1 = float(data_ml_mean[:, base_ml_idx][0])
                            sig_val_wl2 = float(data_ml[:, base_ml_idx + ml_length][0])
                            sig_mean_wl2 = float(data_ml_mean[:, base_ml_idx + ml_length][0])
                            
                            # Calculate optical density for both wavelengths
                            od_wl1 = -np.log(sig_val_wl1 / sig_mean_wl1) if sig_mean_wl1 > 0 else 0
                            od_wl2 = -np.log(sig_val_wl2 / sig_mean_wl2) if sig_mean_wl2 > 0 else 0
                            
                            # Apply filters to OD if enabled (same logic as Delta OD mode)
                            hp_filter_enabled = sm.hp_filter_enable.buf[0] != 0
                            lp_filter_enabled = sm.lp_filter_enable.buf[0] != 0
                            
                            if hp_filter_enabled or lp_filter_enabled:
                                # Calculate sampling frequency
                                fs = 1.0 / dt
                                
                                # Filter wavelength 1 OD
                                filtered_od_wl1 = od_wl1
                                if hp_filter_enabled:
                                    hp_cutoff = struct.unpack('f', sm.hp_cutoff_freq.buf[:4])[0]
                                    if hp_cutoff > 0:
                                        alpha_hp = 1.0 - math.exp(-2.0 * math.pi * hp_cutoff / fs)
                                    else:
                                        alpha_hp = 0.0
                                    
                                    if shared_arr_ema_hp[base_ml_idx] == 0.0 and n_samples == 0:
                                        shared_arr_ema_hp[base_ml_idx] = od_wl1
                                    
                                    shared_arr_ema_hp[base_ml_idx] = alpha_hp * od_wl1 + (1.0 - alpha_hp) * shared_arr_ema_hp[base_ml_idx]
                                    filtered_od_wl1 = od_wl1 - shared_arr_ema_hp[base_ml_idx]
                                
                                if lp_filter_enabled:
                                    lp_cutoff = struct.unpack('f', sm.lp_cutoff_freq.buf[:4])[0]
                                    if lp_cutoff > 0:
                                        alpha_lp = 1.0 - math.exp(-2.0 * math.pi * lp_cutoff / fs)
                                    else:
                                        alpha_lp = 0.0
                                    
                                    if shared_arr_ema_lp[base_ml_idx] == 0.0 and n_samples == 0:
                                        shared_arr_ema_lp[base_ml_idx] = filtered_od_wl1
                                    
                                    shared_arr_ema_lp[base_ml_idx] = alpha_lp * filtered_od_wl1 + (1.0 - alpha_lp) * shared_arr_ema_lp[base_ml_idx]
                                    filtered_od_wl1 = shared_arr_ema_lp[base_ml_idx]
                                
                                # Filter wavelength 2 OD
                                filtered_od_wl2 = od_wl2
                                wl2_idx = base_ml_idx + ml_length
                                
                                if hp_filter_enabled:
                                    if shared_arr_ema_hp[wl2_idx] == 0.0 and n_samples == 0:
                                        shared_arr_ema_hp[wl2_idx] = od_wl2
                                    
                                    shared_arr_ema_hp[wl2_idx] = alpha_hp * od_wl2 + (1.0 - alpha_hp) * shared_arr_ema_hp[wl2_idx]
                                    filtered_od_wl2 = od_wl2 - shared_arr_ema_hp[wl2_idx]
                                
                                if lp_filter_enabled:
                                    if shared_arr_ema_lp[wl2_idx] == 0.0 and n_samples == 0:
                                        shared_arr_ema_lp[wl2_idx] = filtered_od_wl2
                                    
                                    shared_arr_ema_lp[wl2_idx] = alpha_lp * filtered_od_wl2 + (1.0 - alpha_lp) * shared_arr_ema_lp[wl2_idx]
                                    filtered_od_wl2 = shared_arr_ema_lp[wl2_idx]
                                
                                # Use filtered OD values
                                od_wl1 = filtered_od_wl1
                                od_wl2 = filtered_od_wl2
                            
                            # Read path length and DPF from shared memory
                            path_length = struct.unpack('f', sm.path_length.buf[:4])[0]
                            dpf = struct.unpack('f', sm.dpf.buf[:4])[0]
                            
                            # Calculate concentration changes using Modified Beer-Lambert Law
                            od_vector = np.array([od_wl1, od_wl2])
                            conc_changes = ext_matrix_inv @ od_vector / (path_length * dpf)
                            
                            delta_hbo = conc_changes[0]  # Change in HbO concentration [μM]
                            delta_hb = conc_changes[1]   # Change in Hb concentration [μM]
                            
                            # Select which value to display
                            if display_mode == 2:
                                display_value = delta_hbo
                            else:  # display_mode == 3
                                display_value = delta_hb
                            
                            # Print for debugging (can be removed later)
                            if n_samples % 100 == 0:  # Print every 100 samples to avoid flooding
                                print(f"OD: λ1={od_wl1:.6f}, λ2={od_wl2:.6f} | ΔHbO={delta_hbo:.6f} μM, ΔHb={delta_hb:.6f} μM")
                        
                        except Exception as e:
                            # Handle any calculation errors
                            display_value = 0.0
                            if n_samples % 1000 == 0:  # Print errors occasionally
                                print(f"Error calculating hemoglobin: {e}")
                    else:
                        display_value = sig_val  # Fallback to raw signal
                    
                    # Convert to Python float for ShareableList compatibility
                    sm.disp_rbuf[si] = float(display_value)
                    sm.acc_rbuf[si] = acc_val
                    if np.isnan(sm.disp_rbuf_time[si-1]):
                        sm.disp_rbuf_time[si] = 0
                    else:
                        sm.disp_rbuf_time[si] = sm.disp_rbuf_time[si-1]+dt
                    sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_wr_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_wr_idx']] + 1) % sm.DISP_RBUF_SIZE
                    raw_bytes_packet = raw_bytes[0:packet_length]
                else:
                    raw_bytes_packet = np.append(raw_bytes_packet, raw_bytes[:packet_length])
                    # current_time = time.time()
                    # elapsed_time = time.time() - previous_time
                    # previous_time = current_time
                    # print(f"Elapsed time in else: {elapsed_time:.4f} seconds")
            else:
                time.sleep(0.0001)
                if not sm.status_shm.buf[sm.STATUS_SHM_IDX['run']]:
                    if sm.status_shm.buf[sm.STATUS_SHM_IDX['update_statemap_file']]:
                        n_samples = 0
                        frame_count = 0  # Reset frame counter when restarting data collection
                        sm.status_shm.buf[sm.STATUS_SHM_IDX['update_statemap_file']] = False
                        # if isinstance(data_power, np.ndarray):
                        #     statemap_folder = os.path.join('..', 'meas', datetime.datetime.now().strftime('%y-%m-%d'))
                        #     pattern = os.path.join(statemap_folder, '*_stateMap.mat')
                        #     state_map_files = glob.glob(pattern)
                        #
                        #     if state_map_files:
                        #         # Find the latest file
                        #         latest_file = max(state_map_files, key=os.path.getmtime)
                        #         mat_data = loadmat(latest_file, struct_as_record=False, squeeze_me=True)
                        #         devInfo = mat_data['devInfo']
                        #         setattr(devInfo, 'dataLEDPowerCalibration', data_power.astype(np.float64))
                        #         opt_power_level_mat = opt_power_level+1
                        #         setattr(devInfo, 'optPowerLevel', opt_power_level_mat.astype(np.float64))
                        #         setattr(devInfo, 'srcPowerLowHigh', src_power_low_high.astype(np.float64))
                        #         setattr(devInfo, 'dSig', dark_sig.astype(np.float64))
                        #         src_module_groups_float64 = [np.array(sublist, dtype=np.float64) for sublist in
                        #                                    src_module_groups]
                        #         setattr(devInfo, 'srcModuleGroups', src_module_groups_float64)
                        #         state_indices = acq_params.mapped_indices+np.array([1,1,2])
                        #         mat_data['stateIndices'] = state_indices.astype(np.float64)
                        #         mat_data['devInfo'] = devInfo
                        #         savemat(latest_file, mat_data)
                        #         sm.status_shm.buf[sm.STATUS_SHM_IDX['update_statemap_file']] = False

        else:
            pow_range = 7
            shared_arr = np.ndarray((7, 1024, 32), dtype=np.uint16, buffer=sm.srcram.buf)
            shared_arr_ml_sig = np.ndarray(ml_length, dtype=np.int16, buffer=sm.ml_sig_values.buf)
            shared_arr_n_poor_srcs = np.ndarray(n_srcs, dtype=np.int16, buffer=sm.n_poor_srcs.buf)
            shared_arr_n_poor_dets = np.ndarray(n_dets, dtype=np.int16, buffer=sm.n_poor_dets.buf)
            shared_arr_plot_disp_info = np.ndarray(6, dtype=np.int16, buffer=sm.plot_display_info.buf)
            if not have_packet_length:
                packet_length = get_packet_length(sm)
                have_packet_length = True
            if sm.status_shm.buf[sm.STATUS_SHM_IDX['fast_power_calib']]:
                print('fast_power_calibration..............................')
                sm.power_calib_level.buf[:2] = struct.pack('H', 0)
                acq_params.srcram = acq_params.create_srcram(acq_params.meas_list, 0)
                acq_params.mapped_indices = acq_params.map_to_measurementlist(acq_params.srcram, acq_params.meas_list)
                np.copyto(shared_arr, acq_params.srcram)
                n_states = len(np.where(acq_params.srcram[0, :, 31] == 0)[0]) + 1
                print('running for level before start running', 0)
                sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
                raw_bytes_temp = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                raw_bytes_packet = get_n_frames(sm, acq_params, packet_length, n_states, 4)
                sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
                n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
                data_ml, data_dark_temp, data_organized_by_state, imu_data = bytes_to_timeseries(raw_bytes_packet,
                                                                                       acq_params.srcram,
                                                                                       acq_params.mapped_indices,
                                                                                       acq_params.meas_list,
                                                                                       n_detb_active,
                                                                                       bool(sm.SYS_STATUS.buf[5]),
                                                                                       bool(sm.SYS_STATUS.buf[4]),
                                                                                       packet_length,
                                                                                       n_imu_boards)

                data_dark = np.nanmean(data_dark_temp, axis=0)
                data_states_dark = data_organized_by_state

                sm.power_calib_level.buf[:2] = struct.pack('H', 1)
                acq_params.srcram = acq_params.create_srcram_for_all_levels(acq_params.meas_list)
                acq_params.mapped_indices = acq_params.map_to_measurementlist(acq_params.srcram, acq_params.meas_list)
                np.copyto(shared_arr, acq_params.srcram)
                n_states = len(np.where(acq_params.srcram[0, :, 31] == 0)[0]) + 1
                print('running for level before start running', 0)
                sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
                raw_bytes_temp = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                raw_bytes_packet = get_n_frames(sm, acq_params, packet_length, n_states, 4)
                sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
                n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]

                srcpower_low_high = np.ones((8 * 7, len(acq_params.meas_list), 2), dtype='uint8')

                for iPower in range(pow_range):
                    acq_params.mapped_indices = acq_params.map_to_measurementlist(acq_params.srcram,
                                                                                  acq_params.meas_list, srcpower_low_high=srcpower_low_high)
                    data_ml, data_dark_temp, data_organized_by_state, imu_data = bytes_to_timeseries(raw_bytes_packet,
                                                                                       acq_params.srcram,
                                                                                       acq_params.mapped_indices,
                                                                                       acq_params.meas_list,
                                                                                       n_detb_active,
                                                                                       bool(sm.SYS_STATUS.buf[5]),
                                                                                       bool(sm.SYS_STATUS.buf[4]),
                                                                                       packet_length,
                                                                                       n_imu_boards)
                    data_ml = np.transpose(data_ml)
                    if iPower == 0:
                        data_states_power = np.zeros((data_organized_by_state.shape[1], data_organized_by_state.shape[2], pow_range))
                        data_power = np.zeros((data_dark_temp.shape[1], pow_range))
                    data_power[:, iPower] = np.mean(data_ml, axis=1, where=~np.isnan(data_ml))
                    data_states_power[:, :, iPower] = np.mean(data_organized_by_state, axis=0,
                                                                  where=~np.isnan(data_organized_by_state))
            else:
                for iPower  in range(pow_range+1):
                    print('running for level ', iPower)
                    sm.power_calib_level.buf[:2] = struct.pack('H', iPower)
                    acq_params.srcram = acq_params.create_srcram(acq_params.meas_list, iPower)
                    acq_params.mapped_indices = acq_params.map_to_measurementlist(acq_params.srcram, acq_params.meas_list)
                    np.copyto(shared_arr, acq_params.srcram)
                    n_states = len(np.where(acq_params.srcram[0, :, 31] == 0)[0])+1
                    print('running for level before start running', iPower)
                    sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
                    raw_bytes_temp = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                    raw_bytes_packet = get_n_frames(sm, acq_params, packet_length, n_states, 4)
                    sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
                    n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                    n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
                    data_ml, data_dark_temp, data_organized_by_state, imu_data = bytes_to_timeseries(raw_bytes_packet, acq_params.srcram,
                                                                                      acq_params.mapped_indices,
                                                                                      acq_params.meas_list, n_detb_active,
                                                                                      bool(sm.SYS_STATUS.buf[5]),
                                                                                      bool(sm.SYS_STATUS.buf[4]),
                                                                                      packet_length,
                                                                                      n_imu_boards)
                    data_ml = np.transpose(data_ml)
                    if iPower > 0:
                        data_power[:, iPower - 1] = np.mean(data_ml, axis=1, where=~np.isnan(data_ml))
                        data_states_power[:, :, iPower - 1] = np.mean(data_organized_by_state, axis=0, where=~np.isnan(data_organized_by_state))
                    else:
                        data_dark = np.nanmean(data_dark_temp, axis=0)
                        data_states_dark = data_organized_by_state
                        data_states_power = np.zeros((data_organized_by_state.shape[1], data_organized_by_state.shape[2], pow_range))
                        data_power = np.zeros((data_dark_temp.shape[1], pow_range))

            # Save `data_dark` and `data_states_dark` for plotting dark state results in the Power Calibration GUI.
            # These results are stored in the `tmp_runtime_data` folder for access by the web application process.
            data_dir = os.path.join('..', 'meas', 'tmp_runtime_data')
            if not os.path.exists(data_dir):
                os.makedirs(data_dir)
            file_path = os.path.join(data_dir, 'dark.mat')
            dark_mat = {'data_dark': data_dark, 'data_states_dark': data_states_dark}
            savemat(file_path, dark_mat)

            thresholds = [-45.7625, -2.2407]
            threshHigh = 10 ** (thresholds[1] / 20)
            threshLow = 10 ** (thresholds[0] / 20)
            n_srcs = acq_params.probe['SD']['nSrcs'][0][0][0][0]
            n_dets = acq_params.probe['SD']['nDets'][0][0][0][0]
            srcram, opt_power_level, dark_sig, src_module_groups, src_power_low_high = power_calibration_dual_levels(acq_params.meas_list, n_srcs, data_power, thresholds, 1)

            time.sleep(5)
            acq_params.srcram = srcram
            np.copyto(shared_arr, acq_params.srcram)
            acq_params.mapped_indices = acq_params.map_to_measurementlist(acq_params.srcram,acq_params.meas_list, src_power_low_high)
            # if power_calib_level == 8, srcram will be uploaded
            sm.power_calib_level.buf[:2] = struct.pack('H', 8)

            lst1 = np.where(acq_params.meas_list[:, 3] == 1)[0]
            lst2 = np.where(acq_params.meas_list[:, 3] == 2)[0]

            sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']] = False
            sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = True
            print('running signal level adjustment')
            sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
            ml_sig_values = np.ones(len(lst1), dtype=np.int16)
            jet_colormap = cm.get_cmap('jet', 80)
            cm_lookup_table = (jet_colormap(np.linspace(0, 1, 80))[:, :3] * 255).astype(np.uint8)
            n_states = len(np.where(acq_params.srcram[0, :, 31] == 0)[0])+1
            time.sleep(0.5)
            # save state indicesc dark sig, power levels and other information as
            # mat file so that it can be loaded in recorder process and save into statemap when its created.
            mat_data = {}
            state_indices = acq_params.mapped_indices + np.array([1, 1, 2])
            mat_data['stateIndices'] = state_indices.astype(np.float64)
            opt_power_level_mat = opt_power_level + 1
            mat_data['optPowerLevel'] =  opt_power_level_mat.astype(np.float64)
            mat_data['srcPowerLowHigh'] = src_power_low_high.astype(np.float64)
            mat_data['dataLEDPowerCalibration'] = data_power.astype(np.float64)
            mat_data['dSig'] = dark_sig.astype(np.float64)
            src_module_groups_float64 = [np.array(sublist, dtype=np.float64) for sublist in
                                         src_module_groups]
            mat_data['srcModuleGroups'] = src_module_groups_float64
            data_dir = os.path.join('..', 'meas', 'tmp_runtime_data')
            if not os.path.exists(data_dir):
                os.makedirs(data_dir)
            file_path = os.path.join(data_dir, 'statemap_additions.mat')
            savemat(file_path, mat_data)
            noise_estimation_done = False
            while True:
                # Noise Estimation - Run once if flag is set
                if sm.status_shm.buf[sm.STATUS_SHM_IDX['noise_estimation']]:
                    if not noise_estimation_done:
                        print('Starting Noise Estimation - Collecting 10 frames...')
                        dt = n_states / 800
                        n_frames_to_collect = 10
                    
                        # Collect 10 frames in a loop
                        data_ml_frames = []
                        for i_frame in range(n_frames_to_collect):
                            raw_bytes_packet_noise = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                            n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                            n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
                            data_ml_frame, data_dark_temp_frame, data_organized_by_state_frame, imu_data_frame = bytes_to_timeseries(
                                raw_bytes_packet_noise, acq_params.srcram,
                                acq_params.mapped_indices,
                                acq_params.meas_list, n_detb_active,
                                bool(sm.SYS_STATUS.buf[5]),
                                bool(sm.SYS_STATUS.buf[4]),
                                packet_length,
                                n_imu_boards)
                            data_ml_frames.append(data_ml_frame)
                        
                        # Stack all frames into single array (n_frames, n_channels)
                        data_ml_noise = np.vstack(data_ml_frames)
                        
                        # Calculate noise statistics (std/mean) for each channel
                        noise_mean = np.nanmean(data_ml_noise, axis=0)
                        noise_std = np.nanstd(data_ml_noise, axis=0)
                        noise_snr = noise_std / noise_mean  # std/mean ratio
                        
                        # Calculate average noise across both wavelengths for display
                        noise_snr_wl1 = noise_snr[lst1]
                        noise_snr_wl2 = noise_snr[lst2]
                        noise_snr_avg = (noise_snr_wl1 + noise_snr_wl2) / 2
                        
                        # Map noise levels to color indices for probe display
                        # Similar to signal level adjustment, but for noise (low noise = good, high noise = bad)
                        ml_noise_values = np.ones(len(lst1), dtype=np.int16)
                        
                        # Define noise thresholds (these can be adjusted)
                        noise_threshold_low = 0.01   # Good: SNR < 1% is excellent
                        noise_threshold_high = 0.10  # Bad: SNR > 10% is poor
                        
                        # Map noise to color scale using similar dB approach as signal level
                        # Convert SNR ratio to dB-like scale: -20*log10(snr)
                        # Higher SNR (more noise) -> higher dB value -> hotter color
                        for i_ml in range(len(lst1)):
                            snr_val = noise_snr_avg[i_ml]
                            if np.isnan(snr_val):
                                ml_noise_values[i_ml] = 1  # Default to good if NaN
                            elif snr_val < noise_threshold_low:
                                ml_noise_values[i_ml] = 1  # Good channels (low noise)
                            elif snr_val > noise_threshold_high:
                                ml_noise_values[i_ml] = 2  # Very noisy channels (flag as problematic)
                            else:
                                # Map to color scale: 0.01 to 0.10 SNR maps to color indices
                                # Convert to dB-like scale
                                snr_db = -20 * np.log10(max(snr_val, 1e-6))  # Prevent log(0)
                                # Map -20dB (snr=0.1) to 20dB (snr=0.01) onto 80 color indices
                                # -20dB = worst (index 1), 20dB = best (index 80)
                                i_col = int(np.ceil((snr_db + 20) * cm_lookup_table.shape[0] / 40))
                                i_col = max(1, min(i_col, cm_lookup_table.shape[0]))
                                ml_noise_values[i_ml] = -i_col
                        
                        # Copy noise values to shared memory for GUI display
                        np.copyto(shared_arr_ml_sig, ml_noise_values)
                        
                        # Save noise estimation results
                        noise_data_dir = os.path.join('..', 'meas', 'tmp_runtime_data')
                        if not os.path.exists(noise_data_dir):
                            os.makedirs(noise_data_dir)
                        noise_file_path = os.path.join(noise_data_dir, 'noise_estimation.mat')
                        
                        noise_data = {
                            'noise_mean': noise_mean,
                            'noise_std': noise_std,
                            'noise_snr': noise_snr,
                            'noise_snr_avg': noise_snr_avg,
                            'n_frames': n_frames_to_collect,
                            'duration_sec': n_frames_to_collect * dt
                        }
                        savemat(noise_file_path, noise_data)
                        
                        print(f'Noise estimation complete: {n_frames_to_collect} frames ({n_frames_to_collect * dt:.2f} seconds)')
                        print(f'Results saved to: {noise_file_path}')
                        print(f'Average SNR (std/mean) across wavelengths: {np.nanmean(noise_snr_avg):.6f}')
                        print(f'SNR range: min={np.nanmin(noise_snr_avg):.6f}, max={np.nanmax(noise_snr_avg):.6f}')
                        
                        # Reset noise estimation done flag - keep noise_estimation flag True to stay in waiting mode
                        # User must press Signal Level Adjustment button to reset noise_estimation flag and continue
                        noise_estimation_done = True
                        print('Noise estimation complete. Press Signal Level Adjustment to continue.')
                        # Don't break - let it continue to else block which will sleep and wait
                    else:
                        time.sleep(0.1)  # Sleep briefly to avoid busy waiting
                else:
                
                    if sm.getStatus('raw_rbuf_wr_idx') != sm.getStatus('raw_rbuf_rd_idx'):
                        print('inside signal level adjustment')
                    if not sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']]:
                        break
                    si = sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] % sm.RAW_RBUF_SLOTS * sm.RAW_RBUF_SLOT_SIZE
                    se = si + sm.RAW_RBUF_SLOT_SIZE
                    sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX[
                        'raw_rbuf_rd_idx']] + 1) % sm.RAW_RBUF_SLOTS
                    raw_bytes_packet_temp = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                    raw_bytes_packet = get_n_frames(sm, acq_params, packet_length,n_states, 2)
                    n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
                    n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
                    data_ml, data_dark_temp, data_organized_by_state, imu_data = bytes_to_timeseries(raw_bytes_packet, acq_params.srcram,
                                                                                        acq_params.mapped_indices,
                                                                                        acq_params.meas_list, n_detb_active,
                                                                                        bool(sm.SYS_STATUS.buf[5]),
                                                                                        bool(sm.SYS_STATUS.buf[4]),
                                                                                        packet_length,
                                                                                        n_imu_boards)

                    data_sig = np.nanmean(data_ml, axis=0)

                    # Plot saturated and poor SNR channels
                    lsth = np.where((data_sig[lst1] > threshHigh) | (data_sig[lst2] > threshHigh))[0]
                    lstl = np.where((data_sig[lst1] < threshLow) | (data_sig[lst2] < threshLow))[0]

                    lsth1 = np.where(data_sig[lst1] > threshHigh)[0]
                    lstl1 = np.where(data_sig[lst1] < threshLow)[0]

                    lsth2 = np.where(data_sig[lst2] > threshHigh)[0]
                    lstl2 = np.where(data_sig[lst2] < threshLow)[0]

                    arr_lengths = np.array([len(lsth), len(lsth1), len(lsth2), len(lstl), len(lstl1), len(lstl2)])

                    ml_idx_sat = lst1[lsth]
                    ml_sig_values = np.ones(len(lst1), dtype=np.int16)
                    ml_sig_values[ml_idx_sat] = 2
                    n_poor_srcs = np.zeros(n_srcs, dtype=np.int16)
                    n_poor_dets = np.zeros(n_dets, dtype=np.int16)

                    lst_tmp1 = lst1[lstl]
                    lst_tmp2 = lst2[lstl]

                    for i_ml in range(len(lstl)):
                        n_poor_srcs[int(acq_params.meas_list[lst_tmp1[i_ml],0])-1] += 1
                        n_poor_dets[int(acq_params.meas_list[lst_tmp1[i_ml],1])-1] += 1
                        i_col = int(np.ceil((20 * np.log10(max(min(min(data_sig[lst_tmp1[i_ml]], data_sig[lst_tmp2[i_ml]]), 1e-2), 1e-4)) + 81) * cm_lookup_table.shape[0] / 41))
                        ml_sig_values[lstl[i_ml]] = -i_col
                    # print('ml_sig_values = ', ml_sig_values)

                    np.copyto(shared_arr_ml_sig, ml_sig_values)
                    np.copyto(shared_arr_n_poor_srcs, n_poor_srcs)
                    np.copyto(shared_arr_n_poor_dets, n_poor_dets)
                    np.copyto(shared_arr_plot_disp_info, arr_lengths)
                    sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_wr_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX[
                        'disp_rbuf_wr_idx']] + 1) % sm.DISP_RBUF_SIZE
                    noise_estimation_done = False
                    time.sleep(0.0001)
            
            # Reset noise estimation done flag when exiting signal level adjustment
            noise_estimation_done = False

    # clean up when shutting down
    sm.close()
    return


def run_intensity_ramp(sm, acq_params):
    """Sweep source power levels and record per-channel mean/std at each level.

    Reads the ramp parameters from shared memory (set by the GUI):
      - ramp_min / ramp_max : raw 16-bit source power to sweep (0-65535, inclusive)
      - ramp_step           : number of steps (power values) from min to max,
                              inclusive of both ends (>= 1). Spacing is log or
                              linear per ramp_log; in log mode min == 0 keeps a
                              dark baseline and the rest log-space from 1 to max.
      - ramp_log            : 1 = log (geometric) spacing, 0 = linear spacing
      - ramp_duration       : seconds of data to collect at each power value

    For every level in the sequence it uploads the matching srcram, acquires for
    the requested duration, and stores the per-channel mean and std of the
    measurement-list signal. Results are written to
    ``meas/<date>/IntensityRamp/IntensityRamp_<timestamp>.mat`` (and a copy to
    ``meas/tmp_runtime_data/intensity_ramp.mat`` for the GUI). The function is
    self-contained and always clears the ``intensity_ramp`` flag and stops
    acquisition before returning, including on error or user cancellation.
    """
    STATUS = sm.STATUS_SHM_IDX

    def _ramp_active():
        return bool(sm.status_shm.buf[STATUS['intensity_ramp']])

    def _upload_srcram(level):
        """Build the srcram for a power level and have the recorder upload it.

        Uses the ``power_calib_level == 8`` handshake, which the recorder only
        services while acquisition is stopped and which does NOT open any data
        files (unlike the run-transition upload path)."""
        sm.status_shm.buf[STATUS['run']] = False
        acq_params.srcram = acq_params.create_srcram_raw(acq_params.meas_list, level)
        acq_params.mapped_indices = acq_params.map_to_measurementlist(
            acq_params.srcram, acq_params.meas_list)
        np.copyto(shared_arr, acq_params.srcram)
        time.sleep(0.1)  # let the recorder register the stop (sys_running -> False)
        sm.power_calib_level.buf[:2] = struct.pack('H', 8)
        t_wait = time.time()
        while struct.unpack('H', sm.power_calib_level.buf[:2])[0] != 0:
            if time.time() - t_wait > 5.0:
                print('Intensity ramp: timed out waiting for srcram upload')
                break
            time.sleep(0.01)
        time.sleep(0.2)  # settle after upload
        return len(np.where(acq_params.srcram[0, :, 31] == 0)[0]) + 1

    packet_length = get_packet_length(sm)
    shared_arr = np.ndarray((7, 1024, 32), dtype=np.uint16, buffer=sm.srcram.buf)

    # --- Read and validate parameters ---
    ramp_min = struct.unpack('H', sm.ramp_min.buf[:2])[0]
    ramp_max = struct.unpack('H', sm.ramp_max.buf[:2])[0]
    ramp_step = struct.unpack('H', sm.ramp_step.buf[:2])[0]
    ramp_duration = struct.unpack('f', sm.ramp_duration.buf[:4])[0]

    if not (ramp_duration > 0):
        ramp_duration = 1.0
    n_steps = max(1, int(ramp_step))  # ramp_step holds the NUMBER of steps/points
    use_log = bool(sm.ramp_log.buf[0])  # 1 = log spacing, 0 = linear

    # Power values from min to max (see math_utils.compute_ramp_levels). Log or
    # linear per the GUI toggle; in log mode min == 0 keeps a dark baseline.
    levels = mu.compute_ramp_levels(ramp_min, ramp_max, n_steps, use_log)

    # Safety cap: a huge step count could request thousands of points (hours of
    # acquisition). Cap the number actually run.
    MAX_RAMP_LEVELS = 1000
    if len(levels) > MAX_RAMP_LEVELS:
        print(f'Intensity ramp: {len(levels)} power values requested; '
              f'capping to {MAX_RAMP_LEVELS} (reduce Steps)')
        levels = levels[:MAX_RAMP_LEVELS]

    print(f'Intensity ramp starting: {len(levels)} {"log" if use_log else "linear"}-spaced '
          f'power values {levels[0]}..{levels[-1]} ({n_steps} steps requested), '
          f'{ramp_duration:.2f}s each')

    # Suppress data-file creation in the recorder while we toggle run per level.
    sm.status_shm.buf[STATUS['sig_level_tuning']] = True
    sm.status_shm.buf[STATUS['run']] = False

    n_detb_active = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
    n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
    acc_active = bool(sm.SYS_STATUS.buf[5])
    aux_active = bool(sm.SYS_STATUS.buf[4])

    ramp_mean = None
    ramp_std = None
    n_frames_per_level = []
    duration_actual = []
    dt_per_level = []

    try:
        for i_level, level in enumerate(levels):
            if not _ramp_active():
                print('Intensity ramp cancelled by user')
                break

            n_states = _upload_srcram(level)
            dt = n_states / 800.0
            n_frames = max(1, int(np.ceil(ramp_duration / dt)))

            # Start acquisition and discard the first (settling) frame.
            sm.status_shm.buf[STATUS['run']] = True
            get_n_frames(sm, acq_params, packet_length, n_states, 1)

            data_ml_frames = []
            t_start = time.time()
            for _ in range(n_frames):
                if not _ramp_active():
                    break
                raw_bytes_packet = get_n_frames(sm, acq_params, packet_length, n_states, 1)
                data_ml_frame, _, _, _ = bytes_to_timeseries(
                    raw_bytes_packet, acq_params.srcram, acq_params.mapped_indices,
                    acq_params.meas_list, n_detb_active, acc_active, aux_active,
                    packet_length, n_imu_boards)
                data_ml_frames.append(data_ml_frame)
            collected = time.time() - t_start

            # Stop acquisition before changing to the next level.
            sm.status_shm.buf[STATUS['run']] = False

            if not data_ml_frames:
                continue
            data_ml_level = np.vstack(data_ml_frames)  # (n_samples, n_channels)
            level_mean = np.nanmean(data_ml_level, axis=0)
            level_std = np.nanstd(data_ml_level, axis=0)

            if ramp_mean is None:
                n_channels = level_mean.shape[0]
                ramp_mean = np.full((n_channels, len(levels)), np.nan)
                ramp_std = np.full((n_channels, len(levels)), np.nan)
            ramp_mean[:, i_level] = level_mean
            ramp_std[:, i_level] = level_std
            n_frames_per_level.append(len(data_ml_frames))
            duration_actual.append(collected)
            dt_per_level.append(dt)
            print(f'Intensity ramp level {level}: {len(data_ml_frames)} frames, '
                  f'{collected:.2f}s, mean(nanmean)={np.nanmean(level_mean):.4g}')

        # --- Save results ---
        data_dir = os.path.join('..', 'meas',
                                datetime.datetime.now().strftime('%y-%m-%d'),
                                'IntensityRamp')
        if not os.path.exists(data_dir):
            os.makedirs(data_dir)
        fname = 'IntensityRamp_' + datetime.datetime.now().strftime('%Y-%m-%d-%H-%M-%S') + '.mat'
        file_path = os.path.join(data_dir, fname)
        ramp_data = {
            'levels': np.array(levels, dtype=np.float64),
            'ramp_mean': ramp_mean if ramp_mean is not None else np.array([]),
            'ramp_std': ramp_std if ramp_std is not None else np.array([]),
            'duration_requested_sec': float(ramp_duration),
            'duration_actual_sec': np.array(duration_actual, dtype=np.float64),
            'n_frames_per_level': np.array(n_frames_per_level, dtype=np.float64),
            'dt_per_level_sec': np.array(dt_per_level, dtype=np.float64),
            'meas_list': acq_params.meas_list.astype(np.float64),
        }
        savemat(file_path, ramp_data)
        tmp_dir = os.path.join('..', 'meas', 'tmp_runtime_data')
        if not os.path.exists(tmp_dir):
            os.makedirs(tmp_dir)
        savemat(os.path.join(tmp_dir, 'intensity_ramp.mat'), ramp_data)
        print(f'Intensity ramp complete. Saved to {file_path}')
    except Exception as exc:
        print(f'Intensity ramp error: {exc}')
    finally:
        # Always leave the sources OFF (level 0) and return the system to idle.
        try:
            _upload_srcram(0)
        except Exception as exc:
            print(f'Intensity ramp: failed to switch sources off: {exc}')
        sm.status_shm.buf[STATUS['run']] = False
        sm.status_shm.buf[STATUS['sig_level_tuning']] = False
        sm.status_shm.buf[STATUS['intensity_ramp']] = False


def get_packet_length(sm):
    header_indicator = np.array([254])  # byte indicating the header
    detector_header_indicator = np.array([253, 252])  # bytes indicating the detector header
    state_number_length = 2
    sample_counter_length = 1
    n_det_per_board = 8
    n_bytes_per_det = 3
    n_det_boards = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
    n_imu_boards = struct.unpack("i", sm.SYS_STATUS.buf[6:])[0]
    n_detectors = n_det_per_board * n_det_boards

    if bool(sm.SYS_STATUS.buf[5]):
        acc_bytes = 18
    else:
        acc_bytes = 0

    if bool(sm.SYS_STATUS.buf[4]):
        aux_bytes = 8
    else:
        aux_bytes = 0

    # Estimate package length
    det_bytes_per_board = n_det_per_board * n_bytes_per_det + len(
        detector_header_indicator) + sample_counter_length + 1
    payload_size = (n_det_boards+n_imu_boards) * det_bytes_per_board
    offset = len(header_indicator) + state_number_length + aux_bytes  # offset for first payload byte
    packet_length = offset + payload_size + acc_bytes
    print('packet_length', packet_length)
    return packet_length

def get_n_frames(sm, acq_params, packet_length, n_states, n):
    # raw_bytes_packet = np.array([], dtype=np.uint8)
    raw_bytes_packet = np.zeros(packet_length * n_states, dtype=np.uint8)
    # print('raw_bytes_packet_shape',raw_bytes_packet.shape)
    frame_counter = 0
    # print('beginning get n_frames')
    previous_time = time.time()
    while True:
        if sm.getStatus('raw_rbuf_wr_idx') != sm.getStatus('raw_rbuf_rd_idx'):
            # get raw data from n states
            si = sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] % sm.RAW_RBUF_SLOTS * sm.RAW_RBUF_SLOT_SIZE
            se = si + sm.RAW_RBUF_SLOT_SIZE
            buf = array.array('B', sm.raw_rbuf.buf[si:se])
            sm.status_shm.buf[sm.STATUS_SHM_IDX['raw_rbuf_rd_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX[
                'raw_rbuf_rd_idx']] + 1) % sm.RAW_RBUF_SLOTS
            raw_bytes = np.frombuffer(buf, dtype=np.uint8)

            if raw_bytes[1] == n_states-1 and np.any(raw_bytes_packet != 0): #len(raw_bytes_packet) != 0:
                idx = int(raw_bytes[1])  # Convert to int to avoid uint8 overflow
                raw_bytes_packet[idx*packet_length:(idx+1)*packet_length] = raw_bytes[:packet_length]
                frame_counter += 1
                if frame_counter >= n:
                    break
            else:
                # raw_bytes_packet = np.append(raw_bytes_packet, raw_bytes[:packet_length])
                # print('current byte index and length', raw_bytes[1]*packet_length, (raw_bytes[1]+1)*packet_length)
                idx = int(raw_bytes[1])  # Convert to int to avoid uint8 overflow
                raw_bytes_packet[idx*packet_length:(idx+1)*packet_length] = raw_bytes[:packet_length]
                previous_time, elapsed_time = get_lapsed_time(previous_time)
                # print(f"Elapsed time in get n frames: {elapsed_time:.4f} seconds")
                # print('raw bytes[1] and n_states:', raw_bytes[1], n_states)
        else:
            time.sleep(0.0001)
        if not sm.status_shm.buf[sm.STATUS_SHM_IDX['run']]:
            break

    print('end get n_frames')
    return raw_bytes_packet

def power_calibration_dual_levels(ml, nSrcs, dataLEDPowerCalibration, thresholds, flagSpatialMultiplex):
    rhoSDS = ml[:, 4]

    # rhoSDS = np.zeros((ml.shape[0],))
    # for iML in range(ml.shape[0]):
    #     iS = int(ml[iML, 0]) - 1
    #     iD = int(ml[iML, 1]) - 1
    #     rhoSDS[iML] = np.sqrt(np.sum((SD.SrcPos3D[iS, :] - SD.DetPos3D[iD, :]) ** 2))
    # if flagSpatialMultiplex and nSrcs == 56:
    #     srcModuleGroups = [[1, 3, 5], [2, 4, 6], [7]]
    #
    # else:
    #     srcModuleGroups = [[1], [2], [3], [4], [5], [6], [7]]
    #     srcModuleGroups = srcModuleGroups[0:int(np.ceil((nSrcs - 0.1) / 8))]

    srcModuleGroups = [[1], [2], [3], [4], [5], [6], [7]]
    srcModuleGroups_length = len(srcModuleGroups)

    lstSMS = [[{} for _ in range(2)] for _ in range(8)]

    for iSg in range(srcModuleGroups_length):
        for iWav in range(2):
            for iSrc in range(8):
                lstSMS[iSrc][iWav][iSg] = []
                for iMod in srcModuleGroups[iSg]:
                    lst = np.where(
                        (ml[:, 0] == ((iMod - 1) * 8 + iSrc + 1)) & (ml[:, 3] == iWav + 1) & (rhoSDS >= 0) & (
                                rhoSDS <= 100))[0] #FIXME - 100 is hardcoded. Add edit box so that use can change it.
                    lstSMS[iSrc][iWav][iSg] = np.append(lstSMS[iSrc][iWav][iSg], lst)

    threshHigh = 10 ** (thresholds[1] / 20)
    threshLow = 10 ** (thresholds[0] / 20)

    optPowerLevel = np.zeros((8, 2, 2, srcModuleGroups_length))

    for iSg in range(srcModuleGroups_length):
        numDetGood12 = np.zeros((8, 7, 7, 2))
        numDetGood2 = np.zeros((8, 7, 7, 2))
        for iWav in range(2):
            for iSrc in range(8):
                for iPow1 in range(6):
                    for iPow2 in range(iPow1 + 1, 7):
                        lst = lstSMS[iSrc][iWav][iSg]
                        lst = lst.astype(int)
                        lstGood12 = np.where((dataLEDPowerCalibration[lst, iPow1] > threshLow) &
                                             (dataLEDPowerCalibration[lst, iPow1] < threshHigh) |
                                             (dataLEDPowerCalibration[lst, iPow2] > threshLow) &
                                             (dataLEDPowerCalibration[lst, iPow2] < threshHigh))[0]
                        numDetGood12[iSrc, iPow1, iPow2, iWav] = len(lstGood12)
                        lstGood2 = np.where((dataLEDPowerCalibration[lst, iPow2] > threshLow) &
                                            (dataLEDPowerCalibration[lst, iPow2] < threshHigh))[0]
                        numDetGood2[iSrc, iPow1, iPow2, iWav] = len(lstGood2)

                ic, ir = np.where(numDetGood12[iSrc, :, :, iWav].T == np.max(numDetGood12[iSrc, :, :, iWav]))
                ic2, ir2 = np.where((numDetGood12[iSrc, :, :, iWav].T == np.max(numDetGood12[iSrc, :, :, iWav])) &
                                    (numDetGood2[iSrc, :, :, iWav].T > 0))

                if True:
                    if True:  # not ir2.any():
                        optPowerLevel[iSrc, 0, iWav, iSg] = ir[0]  # [-1]
                        optPowerLevel[iSrc, 1, iWav, iSg] = ic[0]  # [-1]
                    else:
                        # require 1 or more channels to use the high power
                        optPowerLevel[iSrc, 0, iWav, iSg] = ir2[-1]
                        optPowerLevel[iSrc, 1, iWav, iSg] = ic2[-1]
                else:
                    optPowerLevel[iSrc, 0, iWav, iSg] = 7
                    optPowerLevel[iSrc, 1, iWav, iSg] = 7

    # Initialize dSig and srcPowerLowHigh
    dSig = np.zeros(len(ml))
    nDets = max(ml[:, 1])
    srcPowerLowHigh = np.zeros((8 * 7, int(nDets), 2))
    maxPower = np.round(np.logspace(3, np.log10(2 ** 16 - 1), 7)).astype(int)

    for iML in range(len(ml)):
        iS = int((ml[iML, 0] - 1) % 8)
        iD = int(ml[iML, 1] - 1)
        iW = int(ml[iML, 3] - 1)

        iSrcModule = np.ceil(ml[iML, 0] / 8)
        # iSg = next((ii for ii, src in enumerate(srcModuleGroups) if (iSrcModule + 1) in src), -1)

        iSg = 0
        ii = 0

        while ii < len(srcModuleGroups):
            ii += 1
            if sum([1 for item in srcModuleGroups[ii - 1] if iSrcModule == item]) > 0:
                iSg = ii - 1
                break

        iPL1 = int(optPowerLevel[iS, 0, iW, iSg])
        iPL2 = int(optPowerLevel[iS, 1, iW, iSg])

        if (threshLow < dataLEDPowerCalibration[iML, iPL2] < threshHigh):
            srcPowerLowHigh[int(ml[iML, 0]) - 1, iD, iW] = 2
            dSig[iML] = dataLEDPowerCalibration[iML, iPL2]
        else:
            srcPowerLowHigh[int(ml[iML, 0]) - 1, iD, iW] = 1
            dSig[iML] = dataLEDPowerCalibration[iML, iPL1]

    # Create the statemap
    srcram = np.zeros((7, 1024, 32), dtype=np.uint8)
    srcram[:, :, 20] = 1
    srcram[:, :,
    30] = 1  # using this bit as a hackfor identifying source 0 when we look at 5 bits in mapToMeasurementList()

    lstS = np.unique(ml[:, 0])
    nSrcModules = 7
    iState = 0

    srcModuleGroups = [[1, 2, 3, 4, 5, 6, 7]]
    srcModuleGroups_length = len(srcModuleGroups)
    for iSg in range(srcModuleGroups_length):
        for iS in range(1, 9):
            lstSMG = srcModuleGroups[iSg]

            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(
                    maxPower[int(optPowerLevel[iS - 1, 0, 0, lstSMG[iSrcMod] - 1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2), range(0,
                                                                                             4))  # Select the source for wavelength 1
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 1
            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(
                    maxPower[int(optPowerLevel[iS - 1, 0, 1, lstSMG[iSrcMod] - 1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2 + 1), range(0, 4))
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 1

    iState += 1

    if flagSpatialMultiplex and nSrcs == 56:
        srcModuleGroups = [[1, 3, 5], [2, 4, 6], [7]]
    else:
        srcModuleGroups = [[1], [2], [3], [4], [5], [6], [7]]
        srcModuleGroups = srcModuleGroups[0:int(np.ceil((nSrcs - 0.1) / 8))]

    srcModuleGroups_length = len(srcModuleGroups)

    for iSg in range(srcModuleGroups_length):
        for iS in range(1, 9):  # Equivalent to 1:8 in MATLAB
            lstSMG = srcModuleGroups[iSg]

            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(
                    maxPower[int(optPowerLevel[iS - 1, 1, 0, lstSMG[iSrcMod] - 1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2), range(0,
                                                                                             4))  # Select the source for wavelength 1
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 1
            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(
                    maxPower[int(optPowerLevel[iS - 1, 1, 1, lstSMG[iSrcMod] - 1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2 + 1), range(0, 4))
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 2
    srcram[:, iState - 1:, 31] = 1  # mark sequence end

    print('src ram states after dual power calibration:.....', iState)

    return srcram, optPowerLevel, dSig, srcModuleGroups, srcPowerLowHigh



def bytes_to_timeseries(raw_bytes, srcram, mapped_indices, meas_list, n_det_boards, acc_active, aux_active, packet_length, n_imub_boards=0):
    """
    
    """
    # raw_bytes = np.frombuffer(raw_bytes, dtype=np.uint8)

    # header_indicator = np.array([254])  # byte indicating the header
    # detector_header_indicator = np.array([253, 252])  # bytes indicating the detector header
    # state_number_length = 2
    # sample_counter_length = 1
    n_det_per_board = 8
    n_bytes_per_det = 3
    # # n_det_boards = struct.unpack("i", sm.SYS_STATUS.buf[:4])[0]
    # n_detectors = n_det_per_board * n_det_boards
    #
    # if bool(acc_active):
    #     acc_bytes = 18
    # else:
    #     acc_bytes = 0
    #
    # if bool(aux_active):
    #     aux_bytes = 8
    # else:
    #     aux_bytes = 0
    #
    # # Estimate package length
    # det_bytes_per_board = n_det_per_board * n_bytes_per_det + len(detector_header_indicator) + sample_counter_length + 1
    # payload_size = n_det_boards * det_bytes_per_board
    # offset = len(header_indicator) + state_number_length + aux_bytes  # offset for first payload byte
    # packet_length = offset + payload_size + acc_bytes
    num_packets = len(raw_bytes) // packet_length
    reshaped_data = raw_bytes[:num_packets * packet_length].reshape(num_packets, packet_length).T

    det_indices = [14 + i * 28 + j * 3 for i in range(n_det_boards) for j in range(n_det_per_board)]

    det_data = reshaped_data[det_indices, :]
    det_data = det_data.astype(np.float64)
    for ii in range(1, n_bytes_per_det):
        det_indices = [(14 + ii) + i * 28 + j * 3 for i in range(n_det_boards) for j in range(n_det_per_board)]
        det_data = det_data + reshaped_data[det_indices, :].astype(np.float64) * pow(256, ii)

    det_data = (det_data > pow(2, 23 - 1)) * pow(2, 24) - det_data

    n_states = len(np.where(srcram[0,:,31]==0)[0])+1
    n_frames = int(np.ceil(det_data.shape[1] / n_states))
    data_organized_by_state = np.full((n_states * n_frames, n_det_per_board * n_det_boards), np.nan)
    # indices = list(range(int(raw_bytes[1]), int(raw_bytes[1]) + det_data.shape[1]))
    indices = list(range(0,  det_data.shape[1])) ## please verify this
    data_organized_by_state[indices, :] = det_data.T
    data_organized_by_state = np.reshape(data_organized_by_state, (n_states, n_frames, n_det_per_board * n_det_boards), order='F')
    data_organized_by_state = np.transpose(data_organized_by_state, (1, 2, 0))
    data_organized_by_state = np.roll(data_organized_by_state, shift=-1, axis=2)
    data_organized_by_state = data_organized_by_state / (237 * (pow(2, 15) - 1))
    data_ml = np.array([[np.nan] * meas_list.shape[0]] * data_organized_by_state.shape[0])
    data_dark = np.array([[np.nan] * meas_list.shape[0]] * data_organized_by_state.shape[0])
    for ki in range(0, meas_list.shape[0]):
        data_ml[:, ki] = data_organized_by_state[:, mapped_indices[ki, 1], mapped_indices[ki, 0]]
        data_dark[:, ki] = data_organized_by_state[:, mapped_indices[ki, 1], mapped_indices[ki, 2]]

    data_ml[data_ml < 0] = 1e-6

    # IMU data processing
    imu_data = None
    if n_imub_boards > 0:
        # IMU constants
        n_imu_per_board = 8
        imu_data_length = 28  # Total bytes per IMU board
        
        # IMU data starts after detector data
        # Detector data: 14 (header+state+aux) + n_det_boards * 28 (each detector board)
        imu_start_idx = 11 + n_det_boards * 28
        
        # Extract IMU counters for all boards at once
        counter_indices = np.array([imu_start_idx + board_idx * imu_data_length + 2 
                                   for board_idx in range(n_imub_boards)])
        imu_counters = reshaped_data[counter_indices, :]  # Shape: (n_imub_boards, num_packets)
        imu_ids = imu_counters % 8  # Which IMU (0-7) for each board and packet
        # Create indices for all sensor data at once
        data_start_indices = np.array([imu_start_idx + board_idx * imu_data_length + 3 
                                      for board_idx in range(n_imub_boards)])
        
        # Extract all sensor data using vectorized operations
        # Temperature (bytes 0,1)
        temp_low = reshaped_data[data_start_indices[:, np.newaxis] + 0, np.arange(num_packets)]
        temp_high = reshaped_data[data_start_indices[:, np.newaxis] + 1, np.arange(num_packets)]
        temp_values = (temp_low.astype(np.float64) + temp_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Gyroscope X (bytes 2,3)
        gyro_x_low = reshaped_data[data_start_indices[:, np.newaxis] + 2, np.arange(num_packets)]
        gyro_x_high = reshaped_data[data_start_indices[:, np.newaxis] + 3, np.arange(num_packets)]
        gyro_x_values = (gyro_x_low.astype(np.float64) + gyro_x_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Gyroscope Y (bytes 4,5)
        gyro_y_low = reshaped_data[data_start_indices[:, np.newaxis] + 4, np.arange(num_packets)]
        gyro_y_high = reshaped_data[data_start_indices[:, np.newaxis] + 5, np.arange(num_packets)]
        gyro_y_values = (gyro_y_low.astype(np.float64) + gyro_y_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Gyroscope Z (bytes 6,7)
        gyro_z_low = reshaped_data[data_start_indices[:, np.newaxis] + 6, np.arange(num_packets)]
        gyro_z_high = reshaped_data[data_start_indices[:, np.newaxis] + 7, np.arange(num_packets)]
        gyro_z_values = (gyro_z_low.astype(np.float64) + gyro_z_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Accelerometer X (bytes 8,9)
        acc_x_low = reshaped_data[data_start_indices[:, np.newaxis] + 8, np.arange(num_packets)]
        acc_x_high = reshaped_data[data_start_indices[:, np.newaxis] + 9, np.arange(num_packets)]
        acc_x_values = (acc_x_low.astype(np.float64) + acc_x_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Accelerometer Y (bytes 10,11)
        acc_y_low = reshaped_data[data_start_indices[:, np.newaxis] + 10, np.arange(num_packets)]
        acc_y_high = reshaped_data[data_start_indices[:, np.newaxis] + 11, np.arange(num_packets)]
        acc_y_values = (acc_y_low.astype(np.float64) + acc_y_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Accelerometer Z (bytes 12,13)
        acc_z_low = reshaped_data[data_start_indices[:, np.newaxis] + 12, np.arange(num_packets)]
        acc_z_high = reshaped_data[data_start_indices[:, np.newaxis] + 13, np.arange(num_packets)]
        acc_z_values = (acc_z_low.astype(np.float64) + acc_z_high.astype(np.float64) * 256).astype(np.int16).astype(np.float64)
        
        # Organize data by IMU ID - each packet has one sample per board
        # First, determine how many samples each IMU will have
        max_samples_per_imu = 0
        for board_idx in range(n_imub_boards):
            for imu_idx in range(n_imu_per_board):
                samples_for_this_imu = np.sum(imu_ids[board_idx, :] == imu_idx)
                max_samples_per_imu = max(max_samples_per_imu, samples_for_this_imu)
        
        # Pre-allocate final matrix: (n_imub_boards, n_imu_per_board, 7, max_samples_per_imu)
        imu_data = np.full((n_imub_boards, n_imu_per_board, 7, max_samples_per_imu), np.nan)
        
        # Fill the data for each board and IMU
        for board_idx in range(n_imub_boards):
            for imu_idx in range(n_imu_per_board):
                # Find packets where this specific IMU appears for this board
                packet_mask = (imu_ids[board_idx, :] == imu_idx)
                packet_indices = np.where(packet_mask)[0]
                
                if len(packet_indices) > 0:
                    # Extract data for this specific IMU
                    imu_data[board_idx, imu_idx, 0, :len(packet_indices)] = temp_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 1, :len(packet_indices)] = gyro_x_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 2, :len(packet_indices)] = gyro_y_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 3, :len(packet_indices)] = gyro_z_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 4, :len(packet_indices)] = acc_x_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 5, :len(packet_indices)] = acc_y_values[board_idx, packet_indices]
                    imu_data[board_idx, imu_idx, 6, :len(packet_indices)] = acc_z_values[board_idx, packet_indices]

    return data_ml, data_dark, data_organized_by_state, imu_data

def get_lapsed_time(previous_time):
    current_time = time.time()
    elapsed_time = time.time() - previous_time
    return current_time, elapsed_time








