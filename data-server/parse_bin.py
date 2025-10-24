import numpy as np
import scipy
import os
import configparser
import math_utils as mu

from fontTools.feaLib.ast import deviceToString

import parameter_parser
import glob
from scipy.io import loadmat, savemat
from scipy.signal import welch
import matplotlib.pyplot as plt

def bytes_to_2d_array(data, packet_length):
    """
    Converts a byte array into a 2D array where each column represents a single packet.
    Assumes packets have a fixed length.
    """
    # Find indices of 254, which marks the start of each packet
    start_indices = np.where(data == 254)[0]

    # Verify packet lengths are consistent
    # if not np.all(np.diff(start_indices) == packet_length):
    #     raise ValueError("Inconsistent packet lengths detected!")

    # Reshape data into a 2D array
    num_packets = len(data)//packet_length
    reshaped_data = data[:num_packets * packet_length].reshape(num_packets, packet_length).T
    det_boards = 18
    det_per_board = 8
    n_det = det_boards*det_per_board
    bytes_per_det = 3

    indices = [14 + i * 28 + j * 3 for i in range(det_boards) for j in range(det_per_board)]

    B = reshaped_data[indices,:]
    B = B.astype(np.float64)
    for ii in range(1,bytes_per_det):
        indices = [(14 +ii) + i * 28 + j * 3 for i in range(det_boards) for j in range(det_per_board)]
        B = B+reshaped_data[indices,:].astype(np.float64)*pow(256,ii)

    B = (B > pow(2, 23 - 1)) * pow(2, 24) - B

    n_states = 89
    n_frames = int(np.ceil(B.shape[1]/n_states))
    dataOrganizedByState = np.full((n_states*n_frames, det_per_board*det_boards), np.nan)
    indices = list(range(int(data[1]), int(data[1])+B.shape[1]))

    dataOrganizedByState[indices,:] = B.T
    dataOrganizedByState = np.reshape(dataOrganizedByState, (n_states, n_frames, det_per_board * det_boards), order='F')
    dataOrganizedByState = np.transpose(dataOrganizedByState, (1, 2, 0))

    return dataOrganizedByState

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
                                    rhoSDS <= 45))[0]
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
                    if True: #not ir2.any():
                        optPowerLevel[iSrc, 0, iWav, iSg] = ir[0] #[-1]
                        optPowerLevel[iSrc, 1, iWav, iSg] = ic[0] #[-1]
                    else:
                        # require 1 or more channels to use the high power
                        optPowerLevel[iSrc, 0, iWav, iSg] = ir2[-1]
                        optPowerLevel[iSrc, 1, iWav, iSg] = ic2[-1]
                else:
                    optPowerLevel[iSrc, 0, iWav, iSg] = 7
                    optPowerLevel[iSrc, 1, iWav, iSg] = 7

    # Initialize dSig and srcPowerLowHigh
    dSig = np.zeros(len(ml))
    nDets = max(ml[:,1])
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
    srcram[:, :,30] = 1  # using this bit as a hackfor identifying source 0 when we look at 5 bits in mapToMeasurementList()

    lstS = np.unique(ml[:, 0])
    nSrcModules = 7
    iState = 0

    srcModuleGroups = [[1, 2, 3, 4, 5, 6, 7]]
    srcModuleGroups_length = len(srcModuleGroups)
    for iSg in range(srcModuleGroups_length):
        for iS in range(1, 9):
            lstSMG = srcModuleGroups[iSg]

            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(maxPower[int(optPowerLevel[iS - 1, 0, 0, lstSMG[iSrcMod]-1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2), range(0,4))  # Select the source for wavelength 1
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 1
            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(maxPower[int(optPowerLevel[iS - 1, 0, 1, lstSMG[iSrcMod]-1])], range(0, 16))  # Set the power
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
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(maxPower[int(optPowerLevel[iS - 1, 1, 0, lstSMG[iSrcMod]-1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2), range(0,4))  # Select the source for wavelength 1
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 1
            for iSrcMod in range(len(lstSMG)):
                srcram[lstSMG[iSrcMod] - 1, iState, 0:16] = mu.bitget(maxPower[int(optPowerLevel[iS - 1, 1, 1, lstSMG[iSrcMod]-1])], range(0, 16))  # Set the power
                srcram[lstSMG[iSrcMod] - 1, iState, 16:20] = mu.bitget(((iS - 1) * 2 + 1), range(0, 4))
                srcram[lstSMG[iSrcMod] - 1, iState, 20] = 0
                srcram[lstSMG[iSrcMod] - 1, iState, 30] = 0

            iState += 2
    srcram[:, iState - 1:, 31] = 1  # mark sequence end

    print('src ram states after dual power calibration:.....', iState)

    return srcram, optPowerLevel, dSig, srcModuleGroups, srcPowerLowHigh

def convert_to_float64(data):
    """
    Recursively traverses a data structure (dict, list, tuple, ndarray)
    and converts any numerical NumPy arrays found within it to float64 dtype.
    Handles nested structures, structured arrays, and object arrays common
    in loaded .mat files.

    Args:
        data: The data structure (potentially nested) to traverse.

    Returns:
        The modified data structure with numerical NumPy arrays converted.
    """
    # Case 0: Handle None explicitly if it appears (e.g., from empty MATLAB cells)
    if data is None:
        return None
    # Case 1: Dictionary
    elif isinstance(data, dict):
        new_dict = {}
        for key, value in data.items():
            # Skip internal keys added by loadmat
            if key.startswith('__') and key.endswith('__'):
                new_dict[key] = value # Keep header/version info
            else:
                new_dict[key] = convert_to_float64(value)
        return new_dict
    # Case 2: List or Tuple
    elif isinstance(data, (list, tuple)):
        # Apply conversion to each item in the sequence
        new_list = [convert_to_float64(item) for item in data]
        # Return the same type (list or tuple)
        return type(data)(new_list)
    # Case 3: NumPy Array
    elif isinstance(data, np.ndarray):
        # Case 3a: Structured Array (dtype has named fields)
        if data.dtype.names:
            print(f"Processing structured array (shape: {data.shape}, dtype names: {data.dtype.names})")
            # Create a copy with the same structured dtype to modify safely
            converted_array = np.copy(data)
            for name in data.dtype.names:
                print(f"  Processing field: '{name}'")
                try:
                    # Recursively convert the data associated with this field name
                    # Accessing data[name] gives an array of all values for that field
                    original_field_data = data[name]
                    converted_field_data = convert_to_float64(original_field_data)
                    # Assign the potentially converted data back to the field in the copy
                    converted_array[name] = converted_field_data
                except Exception as e:
                    # Catch potential errors during conversion or assignment
                    print(f"    Warning: Error processing/assigning field '{name}'. Skipping this field. Error: {e}")
                    # Keep original data in the copy for this field if conversion fails
                    converted_array[name] = data[name] # Or handle differently if needed
            return converted_array

        # Case 3b: Simple Numerical Array (and not structured)
        elif np.issubdtype(data.dtype, np.number):
            # Convert to float64 if it's numerical and not already float64
            if data.dtype != np.float64:
                print(f"Converting numerical array (shape: {data.shape}, dtype: {data.dtype}) to float64")
                return data.astype(np.float64)
            else:
                # Already float64, return as is
                return data

        # Case 3c: Array of Objects (dtype is 'O') - often contains nested data
        elif data.dtype == np.object_:
             print(f"Processing object array (shape: {data.shape})")
             # Need to apply conversion to each element individually.
             # Using np.frompyfunc applies a Python function element-wise
             # and handles the output dtype appropriately. It's generally
             # safer than list comprehension + reshape for complex objects.
             converter_func = np.frompyfunc(convert_to_float64, 1, 1)
             return converter_func(data)

        # Case 3d: Other non-numerical array types (e.g., strings, bools)
        else:
            # No conversion needed for non-numerical, non-structured, non-object arrays
            print(f"Skipping non-convertible array (shape: {data.shape}, dtype: {data.dtype})")
            return data
    # Case 4: Other data types (scalars, strings, etc.)
    else:
        # Return scalars, strings, etc., as is
        return data

def NN22_interpNAN(d):
    d = np.array(d)

    lst1 = np.where(np.isnan(d[1:]) & ~np.isnan(d[:-1]))[0] + 1
    lst2 = np.where(np.isnan(d[:-1]) & ~np.isnan(d[1:]))[0]

    while len(lst1) > 0 or len(lst2) > 0:
        d[lst1] = d[lst1 - 1]
        d[lst2] = d[lst2 + 1]

        lst1 = np.where(np.isnan(d[1:]) & ~np.isnan(d[:-1]))[0] + 1
        lst2 = np.where(np.isnan(d[:-1]) & ~np.isnan(d[1:]))[0]

    return d

if __name__ == "__main__":
    dark_mat = loadmat('C:/Users/sreek/Documents/software/Fix_fastPower_calib_issue/dark.mat')
    data_states_dark = dark_mat['data_states_dark']
    B_permuted = np.transpose(data_states_dark, (2, 0, 1))
    B = B_permuted.reshape((B_permuted.shape[0] * B_permuted.shape[1], B_permuted.shape[2]))
    fs = 800.0  # Sampling frequency - VERIFY
    ysum = None
    f = None
    n = 0
    for ii in range(B.shape[1]):
        d = NN22_interpNAN(B[:, ii])
        if 1:  # np.mean(d) < 1e6:
            f, y = welch(d, fs=800)
            if ysum is None:
                ysum = np.sqrt(y)
            else:
                ysum += np.sqrt(y)
            n += 1
    ysum /= n
    # mat_data = loadmat('C:/Users/sreek/Documents/software/Data_for_dual_powerlevels/ninjaWeb_2025-04-17-17-29-05_stateMap.mat', struct_as_record=False, squeeze_me=True)
    # meas_list = mat_data['nSD'].MeasList
    # rhoSDS = np.zeros((meas_list.shape[0],))
    # SrcPos3D = mat_data['nSD'].SrcPos3D
    # DetPos3D = mat_data['nSD'].DetPos3D
    # for iML in range(meas_list.shape[0]):
    #     iS = int(meas_list[iML, 0]) - 1
    #     iD = int(meas_list[iML, 1]) - 1
    #     rhoSDS[iML] = np.sqrt(np.sum((SrcPos3D[iS, :] - DetPos3D[iD, :]) ** 2))
    # meas_list = np.column_stack((meas_list, rhoSDS))
    # srcram, optPowerLevel, dSig, srcModuleGroups, srcPowerLowHigh = power_calibration_dual_levels(meas_list, 56, mat_data['devInfo'].dataLEDPowerCalibration, [-45.7625, -2.2407], 1)
    # acq_params = parameter_parser.ParameterParser()
    # mapped_indices = acq_params.map_to_measurementlist(srcram, mat_data['nSD'].MeasList, srcPowerLowHigh)
    # savemat('C:/Users/sreek/Documents/software/Data_for_dual_powerlevels/ninjaWeb_2025-04-17-17-29-05_powerDuals.mat',
    #                                                                                                                   {'srcram':srcram,
    #                                                                                                                    'optPowerLevel':optPowerLevel,
    #                                                                                                                    'dSig':dSig,
    #                                                                                                                    'srcModuleGroups':srcModuleGroups,
    #                                                                                                                    'srcPowerLowHigh':srcPowerLowHigh,
    #                                                                                                                    'mapped_indices':mapped_indices})

    # test updating stateMap
    # statemap_folder = 'C:/Users/sreek/Documents/software/Data'
    #
    # pattern = os.path.join(statemap_folder, '*_stateMap.mat')
    # state_map_files = glob.glob(pattern)
    #
    # if state_map_files:
    #     # Find the latest file
    #     latest_file = max(state_map_files, key=os.path.getmtime)
    #     print(latest_file)
    #     mat_data = loadmat(latest_file, struct_as_record=False, squeeze_me=True)
    #     devInfo = mat_data['devInfo']
    #     dataLEDPowerCalibration = np.zeros((100,100), dtype=np.float64)
    #     setattr(devInfo, 'dataLEDPowerCalibration', dataLEDPowerCalibration)
    #     mat_data['devInfo'] = devInfo
    #     savemat(latest_file, mat_data)




    # test config file
    # script_dir = os.path.dirname(os.path.realpath(__file__))
    # settings_file = os.path.join(script_dir, '..', 'probes', 'Config.cfg')
    # configurations = configparser.ConfigParser()
    # configurations.read(settings_file)
    # print(configurations['Settings']['SD_filename'])

    # bin_file = 'C:/Users/sreek/Documents/software/2025-01-17/ninjaNIRS2024_2025-01-17-17-28-28.bin'
    # f = open(bin_file, mode="rb")
    # inputBytes = f.read()
    # f.close()
    # state_map = scipy.io.loadmat('C:/Users/sreek/Documents/software/2025-01-17/ninjaNIRS2024_2025-01-17-17-28-28_stateMap.mat', struct_as_record=True)
    # indices = state_map['stateIndices']
    # indices[:,0:2] = indices[:,0:2]-1
    # indices[:,2] = indices[:,2]-2
    # SD = state_map['nSD']
    # meas_list = SD['MeasList'][0][0]
    # meas_list[:,0:2] = meas_list[:,0:2]-1

    # bin_file = 'C:/Users/sreek/Documents/software/test_calib_files/ninjaWeb_2025-04-17-12-43-01.bin'
    # f = open(bin_file, mode="rb")
    # inputBytes = f.read()
    # f.close()
    # raw1 = np.frombuffer(inputBytes, dtype=np.uint8)
    #
    # bin_file = 'C:/Users/sreek/Documents/software/test_calib_files/25-04-14/LEDPowerCalibration/LEDPowerCalibration_04_2025-04-14-10-50-52.bin'
    # f = open(bin_file, mode="rb")
    # inputBytes = f.read()
    # f.close()
    # raw2 = np.frombuffer(inputBytes, dtype=np.uint8)
    acq_params = parameter_parser.ParameterParser()
    nSD = convert_to_float64(acq_params.probe['SD'])
    print('here')
    # B = bytes_to_2d_array(raw, packet_length=515)
    # B = np.roll(B, shift=-1, axis=2)
    # B = B / (237 * (pow(2, 15) - 1))
    # organizedData = np.array([[np.nan] * meas_list.shape[0]] * B.shape[0])
    # for ki in range(0, meas_list.shape[0]):
    #     organizedData[:, ki] = B[:, indices[ki, 1], indices[ki, 0]]
    #
    # organizedData[organizedData < 0] = 1e-6

    # print(organizedData)








