import sys
from multiprocessing import shared_memory
import parameter_parser
import struct
import numpy as np

class NNSharedMemory:
    # Status shared memory
    STATUS_SHM_NAME = "nn_status_shm"
    STATUS_SHM_FIELDS_INIT = [('run', False),\
                              ('disp_rbuf_rd_idx', 0),\
                              ('disp_rbuf_wr_idx', 0),\
                              ('raw_rbuf_rd_idx', 0),\
                              ('raw_rbuf_wr_idx', 0),\
                              ('power_calib', False), \
                              ('fast_power_calib', False), \
                              ('sig_level_tuning', False),\
                              ('delta_OD', False),\
                              ('update_statemap_file', False),\
                              ('noise_estimation', False),\
                              ('send_lsl_data', True),\
                              ('intensity_ramp', False),\
                              ('shutdown', False)]
    STATUS_SHM_IDX = dict([ (key[0], idx) for idx, key in enumerate(STATUS_SHM_FIELDS_INIT) ])
    STATUS_SHM_SIZE = len(STATUS_SHM_FIELDS_INIT)

    # Display ring buffer
    DISP_RBUF_NAME = "nn_disp_rbuf"
    DISP_RBUF_SIZE = 2**8
    DISP_RBUF_INIT = [float('nan')] * DISP_RBUF_SIZE

    DISP_RBUF_TIME_NAME = "nn_disp_rbuf_time"
    DISP_RBUF_TIME_SIZE = 2**8
    DISP_RBUF_TIME_INIT = [float('nan')] * DISP_RBUF_TIME_SIZE

    # Accelerometer ring buffer
    ACC_RBUF_NAME = "nn_acc_rbuf"
    ACC_RBUF_SIZE = 2**8
    ACC_RBUF_INIT = [float('nan')] * ACC_RBUF_SIZE

    # Raw data ring buffer
    # one state packet per slot, this avoids packets wrapping across the end of the buffer
    RAW_RBUF_NAME = "nn_raw_rbuf"
    RAW_RBUF_SLOTS = 50
    RAW_RBUF_SLOT_SIZE = 1024
    RAW_RBUF_SIZE = RAW_RBUF_SLOTS * RAW_RBUF_SLOT_SIZE

    # store probe, srcram and mapped indices
    SYS_STATUS_NAME = "nn_sys_status_shm"
    SYS_STATUS_SIZE = 10

    # srcram
    srcram_shape = (7, 1024, 32)
    dtype = np.uint16
    srcram_nbytes = np.prod(srcram_shape) * np.dtype(dtype).itemsize

    # measurement list signal values for calibration signal adjustment display
    # ml_sig_values_shape =


    def __init__(self, main = False, parser=False, ml_length=0, n_srcs=0, n_dets=0):
        self.main = main

        if main:
            self.status_shm = shared_memory.SharedMemory(name=self.STATUS_SHM_NAME, create=True, size=self.STATUS_SHM_SIZE)
            self.status_shm.buf[:] = bytearray([x[1] for x in self.STATUS_SHM_FIELDS_INIT]) # initialize status shared memory
            self.disp_rbuf = shared_memory.ShareableList(name=self.DISP_RBUF_NAME, sequence=self.DISP_RBUF_INIT)
            self.disp_rbuf_time = shared_memory.ShareableList(name=self.DISP_RBUF_TIME_NAME, sequence=self.DISP_RBUF_TIME_INIT)
            self.acc_rbuf = shared_memory.ShareableList(name=self.ACC_RBUF_NAME, sequence=self.ACC_RBUF_INIT)
            self.raw_rbuf = shared_memory.SharedMemory(name=self.RAW_RBUF_NAME, create=True, size=self.RAW_RBUF_SIZE)
            self.SYS_STATUS = shared_memory.SharedMemory(name=self.SYS_STATUS_NAME, create=True, size=self.SYS_STATUS_SIZE)
            self.plot_ml_idx = shared_memory.SharedMemory(name='plot_ml_idx', create=True, size=2)
            self.plot_ml_idx.buf[:2] = struct.pack('H', 0)
            self.plot_imu_idx = shared_memory.SharedMemory(name='plot_imu_idx', create=True, size=2)
            self.plot_imu_idx.buf[:2] = struct.pack('H', 255)  # Initialize to 255 for "None" selection
            self.plot_wavelength = shared_memory.SharedMemory(name='plot_wavelength', create=True, size=2)
            self.plot_wavelength.buf[:2] = struct.pack('H', 1)
            self.plot_display_mode = shared_memory.SharedMemory(name='plot_display_mode', create=True, size=2)
            self.plot_display_mode.buf[:2] = struct.pack('H', 1)  # Default to Delta OD
            self.power_calib_level = shared_memory.SharedMemory(name='power_calib_level', create=True, size=2)
            # Intensity ramp parameters (set by the GUI, read by the parser).
            # ramp_min/max are raw 16-bit source power values (0-65535, no formula);
            # ramp_step is the NUMBER of power values from min to max (inclusive),
            # spaced per ramp_log (1=log, 0=linear); ramp_duration is seconds per value.
            self.ramp_min = shared_memory.SharedMemory(name='ramp_min', create=True, size=2)
            self.ramp_min.buf[:2] = struct.pack('H', 0)
            self.ramp_max = shared_memory.SharedMemory(name='ramp_max', create=True, size=2)
            self.ramp_max.buf[:2] = struct.pack('H', 65535)
            self.ramp_step = shared_memory.SharedMemory(name='ramp_step', create=True, size=2)
            self.ramp_step.buf[:2] = struct.pack('H', 8)  # number of steps (points)
            self.ramp_duration = shared_memory.SharedMemory(name='ramp_duration', create=True, size=4)
            self.ramp_duration.buf[:4] = struct.pack('f', 2.0)  # seconds per power value
            self.ramp_log = shared_memory.SharedMemory(name='ramp_log', create=True, size=1)
            self.ramp_log.buf[0] = 1  # 1 = log spacing, 0 = linear
            self.path_length = shared_memory.SharedMemory(name='path_length', create=True, size=4)
            self.path_length.buf[:4] = struct.pack('f', 1.0)  # Default path length = 1.0 cm
            self.dpf = shared_memory.SharedMemory(name='dpf', create=True, size=4)
            self.dpf.buf[:4] = struct.pack('f', 1.0)  # Default DPF = 1.0
            self.lp_filter_enable = shared_memory.SharedMemory(name='lp_filter_enable', create=True, size=1)
            self.lp_filter_enable.buf[0] = 0  # Default: disabled
            self.lp_cutoff_freq = shared_memory.SharedMemory(name='lp_cutoff_freq', create=True, size=4)
            self.lp_cutoff_freq.buf[:4] = struct.pack('f', 0.5)  # Default: 0.5 Hz
            self.hp_filter_enable = shared_memory.SharedMemory(name='hp_filter_enable', create=True, size=1)
            self.hp_filter_enable.buf[0] = 0  # Default: disabled
            self.hp_cutoff_freq = shared_memory.SharedMemory(name='hp_cutoff_freq', create=True, size=4)
            self.hp_cutoff_freq.buf[:4] = struct.pack('f', 0.01)  # Default: 0.01 Hz
            self.baseline_cutoff_freq = shared_memory.SharedMemory(name='baseline_cutoff_freq', create=True, size=4)
            self.baseline_cutoff_freq.buf[:4] = struct.pack('f', 0.032)  # Default: 0.032 Hz (alpha≈0.02 at 10Hz)
            self.srcram = shared_memory.SharedMemory(name='srcram', create=True, size=self.srcram_nbytes)
            # acq_params = parameter_parser.ParameterParser()

            # # get memory size for acq_parameters
            # acq_params_size = (sys.getsizeof(acq_params.srcram) + sys.getsizeof(self.mapped_indices) +
            #                    sys.getsizeof(acq_params.meas_list))
            # self.acq_params = shared_memory.SharedMemory(name='acq_params', create=True, size=acq_params_size)
            # self.acq_params = acq_params

        else:
            self.status_shm = shared_memory.SharedMemory(name=self.STATUS_SHM_NAME, create=False)
            self.disp_rbuf = shared_memory.ShareableList(name=self.DISP_RBUF_NAME)
            self.disp_rbuf_time = shared_memory.ShareableList(name=self.DISP_RBUF_TIME_NAME)
            self.acc_rbuf = shared_memory.ShareableList(name=self.ACC_RBUF_NAME)
            self.raw_rbuf = shared_memory.SharedMemory(name=self.RAW_RBUF_NAME, create=False)
            self.SYS_STATUS = shared_memory.SharedMemory(name=self.SYS_STATUS_NAME, create=False)
            self.plot_ml_idx = shared_memory.SharedMemory(name='plot_ml_idx', create=False)
            self.plot_imu_idx = shared_memory.SharedMemory(name='plot_imu_idx', create=False)
            self.plot_wavelength = shared_memory.SharedMemory(name='plot_wavelength', create=False)
            self.plot_display_mode = shared_memory.SharedMemory(name='plot_display_mode', create=False)
            self.power_calib_level = shared_memory.SharedMemory(name='power_calib_level', create=False)
            self.ramp_min = shared_memory.SharedMemory(name='ramp_min', create=False)
            self.ramp_max = shared_memory.SharedMemory(name='ramp_max', create=False)
            self.ramp_step = shared_memory.SharedMemory(name='ramp_step', create=False)
            self.ramp_duration = shared_memory.SharedMemory(name='ramp_duration', create=False)
            self.ramp_log = shared_memory.SharedMemory(name='ramp_log', create=False)
            self.path_length = shared_memory.SharedMemory(name='path_length', create=False)
            self.dpf = shared_memory.SharedMemory(name='dpf', create=False)
            self.lp_filter_enable = shared_memory.SharedMemory(name='lp_filter_enable', create=False)
            self.lp_cutoff_freq = shared_memory.SharedMemory(name='lp_cutoff_freq', create=False)
            self.hp_filter_enable = shared_memory.SharedMemory(name='hp_filter_enable', create=False)
            self.hp_cutoff_freq = shared_memory.SharedMemory(name='hp_cutoff_freq', create=False)
            self.baseline_cutoff_freq = shared_memory.SharedMemory(name='baseline_cutoff_freq', create=False)
            self.srcram = shared_memory.SharedMemory(name='srcram', create=False)
            if parser:
                ml_sig_dtype = np.int16
                # Convert to int() to avoid numpy type overflow
                ml_sig_values_size = int(ml_length) * np.dtype(ml_sig_dtype).itemsize
                n_poor_srcs_size = int(n_srcs) * np.dtype(ml_sig_dtype).itemsize
                n_poor_dets_size = int(n_dets) * np.dtype(ml_sig_dtype).itemsize
                self.ml_sig_values = shared_memory.SharedMemory(name='ml_sig_values', create=True, size=ml_sig_values_size)
                self.n_poor_srcs = shared_memory.SharedMemory(name='n_poor_srcs', create=True,
                                                                size=n_poor_srcs_size)
                self.n_poor_dets = shared_memory.SharedMemory(name='n_poor_dets', create=True,
                                                                size=n_poor_dets_size)
                self.plot_display_info = shared_memory.SharedMemory(name='plot_display_info', create=True,
                                                              size=6*np.dtype(ml_sig_dtype).itemsize)
                # EMA buffer for low-pass filter (one float per channel)
                ema_lp_size = int(ml_length) * np.dtype(np.float32).itemsize
                self.ema_lp_buffer = shared_memory.SharedMemory(name='ema_lp_buffer', create=True, size=ema_lp_size)
                # EMA buffer for high-pass filter (captures slow drift, one float per channel)
                ema_hp_size = int(ml_length) * np.dtype(np.float32).itemsize
                self.ema_hp_buffer = shared_memory.SharedMemory(name='ema_hp_buffer', create=True, size=ema_hp_size)
                self.ema_lp_buffer = shared_memory.SharedMemory(name='ema_lp_buffer', create=False)
                self.ema_hp_buffer = shared_memory.SharedMemory(name='ema_hp_buffer', create=False)
            else:
                self.ml_sig_values = shared_memory.SharedMemory(name='ml_sig_values', create=False)
                self.n_poor_srcs = shared_memory.SharedMemory(name='n_poor_srcs', create=False)
                self.n_poor_dets = shared_memory.SharedMemory(name='n_poor_dets', create=False)
                self.plot_display_info = shared_memory.SharedMemory(name='plot_display_info', create=False)
            # self.acq_params = parameter_parser.ParameterParser()

    def getStatus(self, key='run'):
        return self.status_shm.buf[self.STATUS_SHM_IDX[key]]

    def close(self):
        self.status_shm.close()
        self.disp_rbuf.shm.close()
        self.disp_rbuf_time.shm.close()
        self.acc_rbuf.shm.close()
        self.raw_rbuf.close()
        self.SYS_STATUS.close()
        self.plot_ml_idx.close()
        self.plot_imu_idx.close()
        self.plot_wavelength.close()
        self.plot_display_mode.close()
        self.power_calib_level.close()
        self.ramp_min.close()
        self.ramp_max.close()
        self.ramp_step.close()
        self.ramp_duration.close()
        self.ramp_log.close()
        self.path_length.close()
        self.dpf.close()
        self.lp_filter_enable.close()
        self.lp_cutoff_freq.close()
        self.hp_filter_enable.close()
        self.hp_cutoff_freq.close()
        self.baseline_cutoff_freq.close()
        self.srcram.close()
        self.ml_sig_values.close()
        self.n_poor_srcs.close()
        self.n_poor_dets.close()
        self.ema_lp_buffer.close()
        self.ema_hp_buffer.close()

        if self.main:
            self.status_shm.unlink()
            self.disp_rbuf.shm.unlink()
            self.disp_rbuf_time.shm.unlink()
            self.acc_rbuf.shm.unlink()
            self.raw_rbuf.unlink()
            self.SYS_STATUS.unlink()
            self.plot_ml_idx.unlink()
            self.plot_imu_idx.unlink()
            self.plot_wavelength.unlink()
            self.plot_display_mode.unlink()
            self.power_calib_level.unlink()
            self.ramp_min.unlink()
            self.ramp_max.unlink()
            self.ramp_step.unlink()
            self.ramp_duration.unlink()
            self.ramp_log.unlink()
            self.path_length.unlink()
            self.dpf.unlink()
            self.lp_filter_enable.unlink()
            self.lp_cutoff_freq.unlink()
            self.hp_filter_enable.unlink()
            self.hp_cutoff_freq.unlink()
            self.baseline_cutoff_freq.unlink()
            self.srcram.unlink()
            self.ml_sig_values.unlink()
            self.n_poor_srcs.unlink()
            self.n_poor_dets.unlink()
            self.ema_lp_buffer.unlink()
            self.ema_hp_buffer.unlink()
        
