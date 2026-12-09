# NinjaNIRS 2022 - Raspberry Pi Zero SPI byte stream recorder
#
# bzim@bu.edu
# Initial version 2023-9-1
#
# start with : bokeh serve nn_bokeh_server4.py --allow-websocket-origin=ninja-pi.local:5006

import time
from threading import Thread
from functools import partial
import struct
import numpy as np
import socket
import datetime
import subprocess
from scipy.io import loadmat
from scipy.signal import welch
import os
import matplotlib.cm as cm
import matplotlib.colors as mcolors
import zipfile
import io
import tempfile
import serial

from bokeh.layouts import column, row, Spacer, layout
from bokeh.models import Button, ColumnDataSource, TextInput, Div, Range1d, DataRange1d, RadioButtonGroup, CheckboxGroup, ToggleButtonGroup, CheckboxButtonGroup, Select, LinearAxis
from bokeh.plotting import figure, curdoc
from bokeh.io import curdoc as curdoc2
from bokeh.models import CustomJS
from bokeh.palettes import Viridis256
from tornado.web import RequestHandler
import sys
sys.path.append('../data-server')
import nn_shared_memory
import math_utils  # shared helper for intensity-ramp log level spacing

import probe_plot, plot_probe_power_calib

# HTTP Request Handlers for File Downloads
class FileDownloadHandler(RequestHandler):
    def get(self, date, filename):
        """Download a specific file"""
        try:
            meas_path = "../meas"
            file_path = os.path.join(meas_path, date, filename)
            
            # Security check - ensure file is within meas directory
            if not os.path.abspath(file_path).startswith(os.path.abspath(meas_path)):
                self.set_status(403)
                self.write({"error": "Access denied"})
                return
            
            if not os.path.exists(file_path):
                self.set_status(404)
                self.write({"error": "File not found"})
                return
            
            # Get file size for Content-Length header
            file_size = os.path.getsize(file_path)
                
            self.set_header('Content-Type', 'application/octet-stream')
            self.set_header('Content-Disposition', f'attachment; filename="{filename}"')
            self.set_header('Content-Length', str(file_size))
            
            # Stream file in chunks to handle large files
            chunk_size = 64 * 1024  # 64KB chunks for better performance
            with open(file_path, 'rb') as f:
                while True:
                    chunk = f.read(chunk_size)
                    if not chunk:
                        break
                    self.write(chunk)
                    self.flush()  # Force immediate sending to client
                    
        except Exception as e:
            self.set_status(500)
            self.write({"error": str(e)})

class BulkDownloadHandler(RequestHandler):
    def get(self, date):
        """Download all files for a date as ZIP"""
        try:
            meas_path = "../meas"
            date_path = os.path.join(meas_path, date)
            
            if not os.path.exists(date_path):
                self.set_status(404)
                self.write({"error": "Date folder not found"})
                return
                
            self.set_header('Content-Type', 'application/zip')
            self.set_header('Content-Disposition', f'attachment; filename="{date}.zip"')
            # Note: We can't set Content-Length for streaming ZIP as size is unknown
            
            # Create a custom streaming ZIP writer
            self._stream_zip_files(date_path)
            
        except Exception as e:
            self.set_status(500)
            self.write({"error": str(e)})
    
    def _stream_zip_files(self, date_path):
        """Stream ZIP file contents without loading everything in memory"""        
        # Create a temporary file for the ZIP
        with tempfile.NamedTemporaryFile() as temp_zip:
            # Write ZIP to temporary file first
            with zipfile.ZipFile(temp_zip, 'w', zipfile.ZIP_DEFLATED, compresslevel=1) as zip_file:
                # Walk through all files and subdirectories recursively
                for root, dirs, files in os.walk(date_path):
                    for filename in files:
                        file_path = os.path.join(root, filename)
                        # Create relative path for the ZIP archive
                        relative_path = os.path.relpath(file_path, date_path)
                        zip_file.write(file_path, relative_path)
            
            # Stream the completed ZIP file
            temp_zip.seek(0)
            chunk_size = 64 * 1024  # 64KB chunks
            while True:
                chunk = temp_zip.read(chunk_size)
                if not chunk:
                    break
                self.write(chunk)
                self.flush()  # Force immediate sending to client

print("\n-----  NinjaNIRS 2024 byte bokeh server -- using NN24SystemClass -----\n")

# ADD THIS LINE here, after doc = curdoc()

# create a plot and style its properties
# source = ColumnDataSource(data=dict(x=[0], y=[0]))
# p = figure(width=1000, height=400,  y_range=(0, 1), x_range=Range1d(0, 30))
# p.xaxis.axis_label = "Time [s]"
# p.yaxis.axis_label = "Voltage [V]"
#
# l = p.line(x='x', y='y', source=source, line_width=2)

initial_time_window = 10
buffer_size = initial_time_window * 10
source = ColumnDataSource(data=dict(x=np.zeros(buffer_size), y=np.zeros(buffer_size)))
# Add accelerometer data source
acc_source = ColumnDataSource(data=dict(x=np.zeros(buffer_size), acc_y=np.zeros(buffer_size)))

# p = figure(width=1000, height=400, y_range=DataRange1d(), x_range=Range1d(0, 10)) # Initial x-range
p = figure(width=1000, height=400, x_range=Range1d(0, 10), y_range=Range1d(-1, 1)) # Start with initial range, will be dynamic
p.xaxis.axis_label = "Time [s]"
p.yaxis.axis_label = "Delta OD"  # Default to Delta OD (display_mode=1)

# Add primary line for voltage data
l = p.line(x='x', y='y', source=source, line_width=2, color='blue', legend_label="Signal")

# Add secondary y-axis for accelerometer data with dynamic range
p.extra_y_ranges = {"acc_range": Range1d(-1, 1)}  # Initial range, will be dynamic
p.add_layout(LinearAxis(y_range_name="acc_range", axis_label="Accelerometer [g]"), 'right')

# Add accelerometer line on secondary y-axis
acc_line = p.line(x='x', y='acc_y', source=acc_source, line_width=2, color='red', 
                  y_range_name="acc_range", legend_label="Accelerometer")

# Configure legend
p.legend.location = "top_left"
p.legend.click_policy = "hide"

doc = curdoc()

# connect to shared memory
sm = nn_shared_memory.NNSharedMemory(main=False)

# Initialize serial connection for RPi status monitoring
try:
    ser = serial.Serial('/dev/serial0', baudrate=100000, timeout=0.1)
    for i in range(5):
        time.sleep(0.05)
        ser.reset_input_buffer()
    serial_connected = True
    print("Serial connection established for RPi status monitoring")
except Exception as e:
    ser = None
    serial_connected = False
    print(f"Could not establish serial connection: {e}")

# Variables to track previous state for transition detection in blocking_task
prev_power_calib_status = False
prev_intensity_ramp_status = False
current_time_window = initial_time_window
async def update(x, y, acc_y=None):
    # Update voltage data source
    new_data = dict(x=x, y=y)
    source.stream(new_data, rollover=buffer_size)
     
    # Update accelerometer data source if provided
    if acc_y is not None:
        acc_data = dict(x=x, acc_y=acc_y)
        acc_source.stream(acc_data, rollover=buffer_size)

    # Update the x-range to show the latest time window
    latest_time = x[-1] if x else 0
    p.x_range.start = latest_time - current_time_window
    p.x_range.end = latest_time
    
    # Dynamic Y-axis scaling for voltage data (left axis)
    all_x = np.array(source.data['x'])
    all_y = np.array(source.data['y'])
    
    # Only consider data within the visible time window
    visible_mask = (all_x >= p.x_range.start) & (all_x <= p.x_range.end)
    if np.any(visible_mask):
        visible_y = all_y[visible_mask]
        # Remove NaN values for range calculation
        visible_y = visible_y[~np.isnan(visible_y)]
        
        if len(visible_y) > 0:
            y_min = np.min(visible_y)
            y_max = np.max(visible_y)
            y_padding = (y_max - y_min) * 0.1
            if y_padding == 0:  # Handle case where all visible y values are the same
                y_padding = 0.1
            p.y_range.start = y_min - y_padding
            p.y_range.end = y_max + y_padding
    
    # Dynamic Y-axis scaling for accelerometer data (right axis)
    if acc_y is not None:
        all_acc_x = np.array(acc_source.data['x'])
        all_acc_y = np.array(acc_source.data['acc_y'])
        
        # Only consider accelerometer data within the visible time window
        acc_visible_mask = (all_acc_x >= p.x_range.start) & (all_acc_x <= p.x_range.end)
        if np.any(acc_visible_mask):
            visible_acc_y = all_acc_y[acc_visible_mask]
            # Remove NaN values for range calculation
            visible_acc_y = visible_acc_y[~np.isnan(visible_acc_y)]
            
            if len(visible_acc_y) > 0:
                acc_y_min = np.min(visible_acc_y)
                acc_y_max = np.max(visible_acc_y)
                acc_y_padding = (acc_y_max - acc_y_min) * 0.1
                if acc_y_padding == 0:  # Handle case where all visible accelerometer values are the same
                    acc_y_padding = 0.1
                p.extra_y_ranges["acc_range"].start = acc_y_min - acc_y_padding
                p.extra_y_ranges["acc_range"].end = acc_y_max + acc_y_padding
    # if y_padding == 0:  # Handle case where all visible y values are the same
    #     y_padding = 0.1  # Or some small fixed value
    # p.y_range.start = y_min - y_padding
    # p.y_range.end = y_max + y_padding

# --- UI Update function triggered by server state changes ---
def update_darkplots_and_ui():
    """Updates dark plots and UI when power calibration finishes on the server."""

    # Update dark state plots
    power_calib_status_div.text = "<span style='color: green;'>Plotting dark state results</span>"
    # load dark states data
    file_path = os.path.join('..', 'meas', 'tmp_runtime_data','dark.mat')
    dark_mat =loadmat(file_path)
    data_dark = dark_mat['data_dark'].flatten()

    # --- Clear previous plot elements ---
    power_calib_dark_level.renderers = []
    power_calib_dark_level.xaxis.visible = False
    power_calib_dark_level.yaxis.visible = False
    power_calib_dark_level.xgrid.grid_line_color = None
    power_calib_dark_level.ygrid.grid_line_color = None
    power_calib_dark_level.background_fill_color = "white"  # Match original background
    power_calib_dark_level.title.text = "Dark Signal Levels"  # Add a title

    # --- Plot Sources (Red Circles) ---
    source_cds = ColumnDataSource(data=dict(x=src_x, y=src_y))
    power_calib_dark_level.scatter(x='x', y='y', source=source_cds, marker='circle', size=5, color='red',
                                   line_color=None)

    # --- Plot Detectors (Blue Circles) ---
    detector_cds = ColumnDataSource(data=dict(x=det_x, y=det_y))
    power_calib_dark_level.scatter(x='x', y='y', source=detector_cds, marker='circle', size=5, color='blue',
                                   line_color=None)

    # --- Prepare data for Dark Signal Lines (Edges) ---
    edge_xs = []
    edge_ys = []
    edge_colors = []
    cmap_func = cm.get_cmap('jet')
    colors_list = cmap_func(np.linspace(0, 1, 64))

    lst = np.where(ml[:, 3] == 1)[0]

    for i in lst:
        s_idx = int(ml[i, 0]) - 1  # Source index (1-based -> 0-based)
        d_idx = int(ml[i, 1]) - 1  # Detector index (1-based -> 0-based)
        dDark_val = data_dark[i]
        xcoords = [src_x[s_idx], det_x[d_idx]]
        ycoords = [src_y[s_idx], det_y[d_idx]]

        log_val = 10 * np.log10(np.abs(dDark_val))
        ceil_val = np.ceil(log_val)
        clamped_val = np.maximum(-63.0, np.minimum(ceil_val, 0.0))
        icm_float = clamped_val + 64.0
        icm = int(icm_float)
        idx = max(0, min(icm - 1, 63)) # Index is now 1-based integer [0, 63]
        rgb_color = colors_list[idx]
        color_hex = mcolors.to_hex(rgb_color, keep_alpha=False)
        edge_xs.append(xcoords)
        edge_ys.append(ycoords)
        edge_colors.append(color_hex)

    edge_source = ColumnDataSource(data=dict(xs=edge_xs, ys=edge_ys, color=edge_colors))
    power_calib_dark_level.multi_line(xs='xs', ys='ys', color='color', source=edge_source, line_width=1.5)

    p_psd = power_calib_dark_level_ps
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
    p_psd.renderers = []
    p_psd.xaxis.visible = True
    p_psd.yaxis.visible = True
    p_psd.xgrid.grid_line_color = 'lightgray'
    p_psd.ygrid.grid_line_color = 'lightgray'
    p_psd.xaxis.axis_label = "Frequency (Hz)"
    p_psd.title.text = 'Power Spectrum Of Dark Signal'

    # Add the line data
    psd_source = ColumnDataSource(data=dict(f=f, y=ysum))
    p_psd.line(x='f', y='y', source=psd_source, line_width=2, color="navy")

    button_run_power_calib.label = "Power Calibration"
    button_run_power_calib.button_type = "default"

    current_sig_level_tuning_status = sm.getStatus('sig_level_tuning')

    if current_sig_level_tuning_status:
        # If server automatically moved to signal tuning, highlight that button
        button_signal_level.button_type = "success"
        power_calib_status_div.text = "<span style='color: green;'>Power Calibration Finished. Signal Level Adjustment active.</span>"
    else:
        # If server did NOT automatically move to signal tuning, just set signal level button to default
        button_signal_level.button_type = "default"
        power_calib_status_div.text = "<span style='color: green;'>Power Calibration finished</span>"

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


def button_run_callback():
    sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
    source.data = dict(x=[], y=[])
    print("Run button pressed")
    # p.renderers = []

def button_stop_callback():
    sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
    print("Stop button pressed")
    # Reset shared memory disp time values
    for i in range(len(sm.disp_rbuf_time)):
        sm.disp_rbuf_time[i] = np.nan

def button_enable_power_calib_callback():
    button_signal_level.disabled = False
    button_run_power_calib.disabled = False
    button_noise_estimation.disabled = False
    button_intensity_ramp.disabled = False
    button_return.disabled = False
    power_calib_status_div.text = "<span style='color: red;'>Press power calibration button to start power calibration</span>"  # Change color when stopped

# --- Callbacks for the three individual mode buttons ---
def button_signal_level_callback():
    if not sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']]:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = True
        sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = True
        sm.status_shm.buf[sm.STATUS_SHM_IDX['noise_estimation']] = False  # Reset noise estimation flag to exit waiting mode
        button_signal_level.button_type = "success"
        button_noise_estimation.button_type = "default"
        power_calib_status_div.text = "<span style='color: green;'>Signal Level Adjustment active.</span>"
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = True
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']] = False
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False # Activating this mode stops others
    # print("Mode: Signal level adjustment")

def button_run_power_calib_callback():
    if not sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']]:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = False
        sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
        sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']] = True
        button_run_power_calib.label = "Calibrating..."
        button_run_power_calib.button_type = "success"
        button_signal_level.button_type = "default"
        power_calib_status_div.text = "<span style='color: green;'>Acquiring power calibration data. It will take less than 30 seconds</span>"
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']] = True
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = False
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False # Activating this mode stops others
    # print("Mode: Power Calibration")

def button_return_callback():
    if not sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']]:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
        sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = False
        sm.status_shm.buf[sm.STATUS_SHM_IDX['noise_estimation']] = False
        sm.status_shm.buf[sm.STATUS_SHM_IDX['intensity_ramp']] = False  # cancel a running ramp
        button_run_power_calib.label = "Power Calibration"
        button_run_power_calib.button_type = "default"
        button_signal_level.button_type = "default"
        button_noise_estimation.button_type = "default"
        button_intensity_ramp.label = "Run Intensity Ramp"
        button_intensity_ramp.button_type = "default"
        power_calib_status_div.text = "<span style='color: green;'></span>"
        button_signal_level.disabled = True
        button_run_power_calib.disabled = True
        button_noise_estimation.disabled = True
        button_intensity_ramp.disabled = True
        button_return.disabled = True

def button_noise_estimation_callback():
    if not sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']]:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['noise_estimation']] = True
        button_noise_estimation.button_type = "success"
        button_signal_level.button_type = "default"
        power_calib_status_div.text = "<span style='color: green;'>Noise Estimation enabled. Press Signal Level Adjustment to start.</span>"
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = False
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']] = False
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False # Activating this mode stops others
    # print("Mode: Return (all calibration/run off)")

def button_intensity_ramp_callback():
    """Start the intensity-ramp characterization sweep.

    Reads min/max/step/duration from the input boxes, validates them, writes
    them to shared memory, and raises the ``intensity_ramp`` flag that the data
    server's parser watches. The parser sweeps the power levels, saving the
    per-channel mean and std at each level, then clears the flag.
    """
    # Don't start while a power calibration or another ramp is in progress.
    if sm.status_shm.buf[sm.STATUS_SHM_IDX['power_calib']]:
        power_calib_status_div.text = "<span style='color: red;'>Finish power calibration before running the ramp</span>"
        return
    if sm.status_shm.buf[sm.STATUS_SHM_IDX['intensity_ramp']]:
        return

    try:
        rmin = int(float(ramp_min_input.value))
        rmax = int(float(ramp_max_input.value))
        rstep = int(float(ramp_step_input.value))
        rdur = float(ramp_duration_input.value)
    except (ValueError, TypeError):
        power_calib_status_div.text = "<span style='color: red;'>Ramp inputs (min, max, step, duration) must be numbers</span>"
        return

    # Validate / clamp. Power is a raw 16-bit source value, 0-65535 (no formula).
    # Steps is a count (also stored as a 16-bit value, so bounded to 65535).
    rmin = max(0, min(65535, rmin))
    rmax = max(0, min(65535, rmax))
    rstep = max(1, min(65535, rstep))
    if rmax < rmin:
        rmin, rmax = rmax, rmin
    if rdur <= 0:
        rdur = 1.0

    # Reflect the validated values back into the input boxes.
    ramp_min_input.value = str(rmin)
    ramp_max_input.value = str(rmax)
    ramp_step_input.value = str(rstep)
    ramp_duration_input.value = f"{rdur:g}"

    # Spacing toggle: checked = log, unchecked = linear.
    use_log = 0 in ramp_log_checkbox.active

    # Push parameters to shared memory, then trigger the parser.
    sm.ramp_min.buf[:2] = struct.pack('H', rmin)
    sm.ramp_max.buf[:2] = struct.pack('H', rmax)
    sm.ramp_step.buf[:2] = struct.pack('H', rstep)
    sm.ramp_duration.buf[:4] = struct.pack('f', rdur)
    sm.ramp_log.buf[0] = 1 if use_log else 0
    sm.status_shm.buf[sm.STATUS_SHM_IDX['run']] = False
    sm.status_shm.buf[sm.STATUS_SHM_IDX['sig_level_tuning']] = False
    sm.status_shm.buf[sm.STATUS_SHM_IDX['intensity_ramp']] = True

    # rstep is the number of steps (power values) from min to max; the shared
    # helper keeps this count identical to the parser's actual sweep.
    n_levels = len(math_utils.compute_ramp_levels(rmin, rmax, rstep, use_log))
    spacing = "log" if use_log else "linear"
    button_intensity_ramp.label = "Ramp running..."
    button_intensity_ramp.button_type = "success"
    button_signal_level.button_type = "default"
    button_noise_estimation.button_type = "default"
    power_calib_status_div.text = (
        f"<span style='color: green;'>Intensity ramp: power {rmin}-{rmax}, "
        f"{rstep} {spacing} steps ({n_levels} values), {rdur:g}s each. Collecting...</span>")

def update_intensity_ramp_done_ui():
    """Reset the intensity-ramp button/status once the parser clears the flag."""
    button_intensity_ramp.label = "Run Intensity Ramp"
    button_intensity_ramp.button_type = "default"
    power_calib_status_div.text = (
        "<span style='color: green;'>Intensity ramp complete. Saved under "
        "meas/&lt;date&gt;/IntensityRamp. Sources off.</span>")

def spatial_multiplexing_callback(attr, old, new):
    pass
    # Update shared memory based on the checkbox state
    # is_active = 0 in new # Checkboxes return a list of active indices
    # sm.status_shm.buf[sm.STATUS_SHM_IDX['spatial_multiplexing_enabled']] = is_active
    # print(f"Spatial Multiplexing: {'Enabled' if is_active else 'Disabled'}")

def fast_calib_callback(attr, old, new):
    # Update shared memory based on the checkbox state
    pass
    # if new:
    #     sm.status_shm.buf[sm.STATUS_SHM_IDX['fast_power_calib']] = True
    #     print('True - fast_power_calib')
    # else:
    #     sm.status_shm.buf[sm.STATUS_SHM_IDX['fast_power_calib']] = False
    #     print('False - fast_power_calib')

# def sds_range_callback(attr, old, new):
#     print(f"SDS Range updated: {new}")
#     # sm.set_config_string('sds_range', new) # Need to implement this in nn_shared_memory

# Callback for Wavelength RadioButtonGroup
def wavelength_callback(attr, old, new):
    selected_wavelength = new + 1
    sm.plot_wavelength.buf[:2] = struct.pack('H', selected_wavelength)

# Callback for Display Mode RadioButtonGroup
def display_mode_callback(attr, old, new):
    # Update shared memory with the selected display mode
    sm.plot_display_mode.buf[:2] = struct.pack('H', new)
    
    # Update y-axis label based on selection
    if new == 0:
        p.yaxis.axis_label = "Signal (V)"
    elif new == 1:
        p.yaxis.axis_label = "Delta OD"
    elif new == 2:
        p.yaxis.axis_label = "HbO (μM)"
    elif new == 3:
        p.yaxis.axis_label = "Hb (μM)"
    
    print(f"Display mode changed to: {['Raw Signal', 'Delta OD', 'HbO', 'Hb'][new]}")

# Callback for Delta OD CheckboxGroup (deprecated - kept for backward compatibility)
def delta_od_callback(attr, old, new):
    if new:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['delta_OD']] = True
    else:
        sm.status_shm.buf[sm.STATUS_SHM_IDX['delta_OD']] = False

def time_window_callback(attr, old, new):
    global current_time_window
    try:
        new_window = float(new)
        if new_window > 0:
            current_time_window = new_window
            # Update plot range based on the latest data point and new window
            if len(source.data['x']) > 0:
                latest_time = source.data['x'][-1]
                p.x_range.start = latest_time - current_time_window
                p.x_range.end = latest_time
        else:
            time_window_input.value = str(current_time_window) # Revert to previous valid value
    except ValueError:
        time_window_input.value = str(current_time_window) # Revert to previous valid value

def get_disk_space():
    try:
        # Execute the df -h / command to get human-readable disk usage for the root filesystem
        result = subprocess.run(['df', '-h', '/'], capture_output=True, text=True, check=True)
        lines = result.stdout.splitlines()
        # The line with the data is the second line
        if len(lines) > 1:
            parts = lines[1].split()
            # Available space is the 4th column (index 3)
            available = parts[3]
            return f"Available SD Card Space: {available}"
        return "Could not parse disk space."
    except FileNotFoundError:
        return "Command 'df' not found."
    except subprocess.CalledProcessError as e:
        return f"Error getting disk space: {e}"
    except Exception as e:
        return f"An unexpected error occurred: {e}"

# Callback for the update memory button
def update_memory_callback():
    memory_div.text = get_disk_space()

def update_rpi_status(voltage, current, temperature, fan_speed):
    """Updates RPi status display elements."""
    rpi_status_line1.text = f"V:{voltage:.2f}V  I:{current:.0f}mA"
    rpi_status_line2.text = f"T:{temperature:.1f}°C  Fan:{fan_speed:4d}RPM"

def blocking_task():
    global prev_power_calib_status, prev_intensity_ramp_status
    x0=0
    while True:
        current_power_calib_status = sm.getStatus('power_calib')
        if prev_power_calib_status == True and current_power_calib_status == False:
            doc.add_next_tick_callback(partial(update_darkplots_and_ui))
        # Detect the intensity ramp finishing (parser clears the flag).
        current_intensity_ramp_status = sm.getStatus('intensity_ramp')
        if prev_intensity_ramp_status and not current_intensity_ramp_status:
            doc.add_next_tick_callback(partial(update_intensity_ramp_done_ui))
        prev_intensity_ramp_status = current_intensity_ramp_status
        if sm.getStatus('disp_rbuf_wr_idx') != sm.getStatus('disp_rbuf_rd_idx'):
            if not sm.getStatus('sig_level_tuning'):
                y = sm.disp_rbuf[sm.getStatus('disp_rbuf_rd_idx')%sm.DISP_RBUF_SIZE]
                x = sm.disp_rbuf_time[sm.getStatus('disp_rbuf_rd_idx')%sm.DISP_RBUF_SIZE]
                # Extract accelerometer data from the same index
                acc_y = sm.acc_rbuf[sm.getStatus('disp_rbuf_rd_idx')%sm.DISP_RBUF_SIZE]
                sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_rd_idx']] = (sm.status_shm.buf[sm.STATUS_SHM_IDX['disp_rbuf_rd_idx']] + 1) % sm.DISP_RBUF_SIZE
                # x = x0/800
                doc.add_next_tick_callback(partial(update, x=[x], y=[y], acc_y=[acc_y]))
                x0 += 1
            else:
                # get ml_sig_vales
                shared_arr_ml_sig = np.ndarray(ml_length, dtype=np.int16, buffer=sm.ml_sig_values.buf)
                # ml_sig_values = np.copy(shared_arr_ml_sig)
                # shared_arr_ = np.ndarray(ml_length, dtype=np.int16, buffer=sm.ml_sig_values.buf)
                ml_sig_values = np.copy(shared_arr_ml_sig)
                shared_arr_n_poor_srcs = np.ndarray(n_srcs, dtype=np.int16, buffer=sm.n_poor_srcs.buf)
                n_poor_srcs = np.copy(shared_arr_n_poor_srcs)
                # print('n_poor_srcs ~ ', n_poor_srcs)
                shared_arr_n_poor_dets = np.ndarray(n_dets, dtype=np.int16, buffer=sm.n_poor_dets.buf)
                n_poor_dets = np.copy(shared_arr_n_poor_dets)

                shared_arr_plot_disp_info = np.ndarray(6, dtype=np.int16, buffer=sm.plot_display_info.buf)
                plot_display_info = np.copy(shared_arr_plot_disp_info)
                # print('n_poor_dets ~ ', n_poor_dets)
                doc.add_next_tick_callback(partial(update_power_calib_plot_safe, power_calib_probe_panel, power_calib_graph.edge_renderer.data_source, power_calib_label_source, power_calib_node_source, ml_sig_values,
                                                   n_poor_srcs, n_poor_dets, poor_snr_srcs_cds, poor_snr_dets_cds, plot_display_info))
                time.sleep(0.5) # this gives time to update calibration part dynamically
        else:
            time.sleep(0.01)
        
        # Read RPi status from serial port
        if serial_connected and ser is not None:
            try:
                if ser.in_waiting > 10:  # large part of a line already waiting
                    linedata = ser.readline()
                    if len(linedata) > 0:
                        try:
                            # Decode and validate the data
                            decoded_line = linedata.decode('utf-8', errors='ignore').strip()
                            if decoded_line and decoded_line[0] == '0':  # Check message id
                                parts = decoded_line.split(',')
                                # Validate we have enough parts (at least 5: message_id, voltage, current, temp, fan_speed)
                                if len(parts) >= 5:
                                    intdata = [int(part.strip()) for part in parts[:5]]
                                    # Validate the data is within reasonable ranges
                                    if 0 <= intdata[1] <= 4095 and 0 <= intdata[2] <= 4095 and 0 <= intdata[3] <= 4095 and 0 <= intdata[4] <= 500:
                                        voltage = (10+47)/10 * 3.3/4095 * intdata[1]
                                        current = 3.3/4095 * 1000 * intdata[2]
                                        temperature = 437.227 - 0.46825*intdata[3]
                                        fan_speed1 = intdata[4] * 30
                                        # Additional validation: check computed values are reasonable
                                        if 0 <= voltage <= 20 and 0 <= current <= 5000 and 0 <= temperature <= 100:
                                            # Update UI with the new values
                                            doc.add_next_tick_callback(partial(update_rpi_status, voltage, current, temperature, fan_speed1))
                        except (ValueError, IndexError, UnicodeDecodeError):
                            # Silently ignore malformed data - this is expected when syncing to data stream
                            pass
            except Exception as e:
                # Only print unexpected errors
                if "device disconnected" not in str(e):
                    pass  # Silently ignore common serial errors

        prev_power_calib_status = current_power_calib_status

def update_power_calib_plot(plot, edge_data_source, ml_sig_values):
    """
    Dynamically updates the visibility and color of edges based on ml_sig_values.

    Args:
        plot (bokeh.plotting.figure): The Bokeh plot object.
        edge_data_source (bokeh.models.ColumnDataSource): The data source for the edges.
        ml_sig_values (numpy.ndarray): A 1D numpy array of signal values for each edge.
    """
    num_edges = len(edge_data_source.data['start'])
    if len(ml_sig_values) != num_edges:
        print(f"Error: Length of ml_sig_values ({len(ml_sig_values)}) does not match the number of edges ({num_edges}).")
        return

    new_alpha = []
    new_line_color = []
    colormap = Viridis256 # Using the Viridis256 palette

    for i, sig_value in enumerate(ml_sig_values):
        if sig_value == 1:
            new_alpha.append(0)
            new_line_color.append("red") # Keep a default color when hidden
        elif sig_value == 2:
            new_alpha.append(1)
            new_line_color.append("red") # Show with a default color
        elif sig_value <= 0:
            color_index = int(abs(sig_value))
            # Adjust index to be within the colormap range (0 to 255)
            adjusted_index = color_index - 1
            if 0 <= adjusted_index < len(colormap):
                new_alpha.append(1)
                new_line_color.append(colormap[adjusted_index])
            else:
                new_alpha.append(1)
                new_line_color.append("red") # Default color if index is out of range
        else:
            # Handle other cases if needed, for now, show with default
            new_alpha.append(1)
            new_line_color.append("slategrey")

    edge_data_source.data['alpha'] = new_alpha
    edge_data_source.data['line_color'] = new_line_color

    # Trigger an update of the plot
    edge_data_source.trigger('data', edge_data_source.data, edge_data_source.data)


def update_power_calib_plot_safe(plot, edge_data_source, label_data_source, node_data_source,  ml_sig_values, n_poor_srcs, n_poor_dets, poor_snr_srcs_cds, poor_snr_dets_cds, plot_display_info):
    """
    Safely updates the visibility and color of edges based on ml_sig_values
    within the Bokeh server's event loop.
    """
    n_src = len(n_poor_srcs)
    n_det = len(n_poor_dets)
    num_nodes = n_src + n_det
    num_edges = len(edge_data_source.data['start'])
    if len(ml_sig_values) != num_edges:
        print(f"Error: Length of ml_sig_values ({len(ml_sig_values)}) does not match the number of edges ({num_edges}).")
        return

    new_alpha = []
    new_line_color = []
    colormap = Viridis256 # Using the Viridis256 palette
    print(ml_sig_values)

    for i, sig_value in enumerate(ml_sig_values):
        if sig_value == 1:
            new_alpha.append(0)
            new_line_color.append("red") # Keep a default color when hidden
        elif sig_value == 2:
            new_alpha.append(1)
            new_line_color.append("red") # Show with a default color
        elif sig_value <= 0:
            color_index = int(abs(sig_value))
            # Adjust index to be within the colormap range (0 to 255)
            adjusted_index = color_index - 1
            new_alpha.append(1)
            new_line_color.append("blue")
            # if 0 <= adjusted_index < len(colormap):
            #     new_alpha.append(1)
            #     new_line_color.append(colormap[adjusted_index])
            # else:
            #     new_alpha.append(1)
            #     new_line_color.append("green") # Default color if index is out of range
        else:
            # Handle other cases if needed, for now, show with default
            new_alpha.append(1)
            new_line_color.append("green")

    edge_data_source.data = dict(alpha=new_alpha, line_color=new_line_color, start=edge_data_source.data['start'], end=edge_data_source.data['end'])

    # update top 6 poor srcs/dets as labels and rest as nodes
    order_poor_srcs = np.argsort(n_poor_srcs)[::-1]
    order_poor_dets = np.argsort(n_poor_dets)[::-1]
    top_poor_src_indices = {idx for idx in order_poor_srcs[:6] if n_poor_srcs[idx] > 0}
    top_poor_det_indices = {idx for idx in order_poor_dets[:6] if n_poor_dets[idx] > 0}
    new_node_alpha = [1.0] * num_nodes
    new_label_alpha = [0.0] * num_nodes

    # Process top poor sources: Hide circle, show label
    for src_idx in top_poor_src_indices:
        new_node_alpha[src_idx] = 0.0  # Hide circle for top poor source
        new_label_alpha[src_idx] = 1.0  # Show label for top poor source

    # Process top poor detectors: Hide circle, show label
    for det_idx in top_poor_det_indices:
        node_idx = n_src + det_idx  # Calculate the overall node index
        new_node_alpha[node_idx] = 0.0  # Hide circle for top poor detector
        new_label_alpha[node_idx] = 1.0  # Show label for top poor detector

    node_data_source.data['alpha'] = new_node_alpha
    label_data_source.data['alpha'] = new_label_alpha

    lsth = plot_display_info[0]
    lsth1 = plot_display_info[1]
    lsth2 = plot_display_info[2]
    lstl = plot_display_info[3]
    lstl1 = plot_display_info[4]
    lstl2 = plot_display_info[5]

    # Create the title string - show "Noise Estimation" during noise estimation, otherwise show signal stats
    if sm.status_shm.buf[sm.STATUS_SHM_IDX['noise_estimation']]:
        title_text = "Noise Estimation"
    else:
        title_text = f"#Sat={lsth} ({lsth1}|{lsth2}) #Poor={lstl} ({lstl1}|{lstl2})"

    # Set the plot title
    plot.title.text = title_text

    # update nodes numbers in the label box
    update_poor_snr_figures(n_poor_srcs, n_poor_dets, poor_snr_srcs_cds, poor_snr_dets_cds)

def update_poor_snr_figures(n_poor_srcs, n_poor_dets, src_cds, det_cds):
    # For Sources
    # print('poor_srcs_shape',n_poor_srcs.shape)
    # print('poor_dets_shape', n_poor_dets.shape)
    order_poor_srcs = np.argsort(n_poor_srcs)[::-1] # Sort in descending order and get indices
    src_str = ''
    for i in range(min(10, len(order_poor_srcs))):
        index = order_poor_srcs[i]
        if n_poor_srcs[index] > 0:
            src_str += f"S{index + 1} ({n_poor_srcs[index]})\n"
            # src_str += f"S{index + 1} \n"

    # For Detectors
    order_poor_dets = np.argsort(n_poor_dets)[::-1] # Sort in descending order and get indices
    det_str = ''
    for i in range(min(10, len(order_poor_dets))):
        index = order_poor_dets[i]
        if n_poor_dets[index] > 0:
            det_str += f"D{index + 1} ({n_poor_dets[index]})\n"

    src_cds.data['text'] = [src_str]
    det_cds.data['text'] = [det_str]

def is_connected_to_internet(host="8.8.8.8", port=53, timeout=3):
    try:
        socket.setdefaulttimeout(timeout)
        socket.socket(socket.AF_INET, socket.SOCK_STREAM).connect((host, port))
        return True
    except socket.error:
        return False

# Python callback when button is clicked
def on_button_click():
    client_time = time_input.value
    if client_time:
        print( f"Button pressed at (client date & time): {client_time}")
        # output.text = f"Button pressed at (client date & time): {client_time}"
    else:
        print("No client time captured. Try again.")
        # output.text = "No client time captured. Try again."

def on_time_update(attr, old, date_str):
    print( f"Button pressed at (client date & time): {date_str}")
    dt_obj = datetime.datetime.strptime(date_str, "%m/%d/%Y, %I:%M:%S %p")
    formatted_date = dt_obj.strftime("%Y-%m-%d %H:%M:%S")
    print(f"Button pressed at (client date & time): {formatted_date}")
    try:
        # Format: 'YYYY-MM-DD HH:MM:SS'
        subprocess.run(['sudo', 'date', '-s', formatted_date], check=True)
        print("System time updated successfully.")
        button_set_date_time.label = "Date and Time was set"
        button_set_date_time.button_type = 'default'
        button_set_date_time.disabled = True
    except subprocess.CalledProcessError as e:
        print(f"Failed to set system time: {e}")
        button_set_date_time.label = "Error! Try again"

if is_connected_to_internet():
    button_set_date_time = Button(label="Date and Time was set", align="center", width=200, disabled=True)
else:
    time_input = TextInput(value="", visible=False)
    button_set_date_time = Button(label="Set date and time", align="center", width=200, button_type='warning')

    # JavaScript to get client’s local date & time
    js_code = """
            var now = new Date();
            var timestamp = now.toLocaleString();  // Gets date & time as a string
            time_input.value = timestamp;  // Store it in hidden TextInput

            console.log("JavaScript executed, new time: " + timestamp);
        """
    button_set_date_time.js_on_click(CustomJS(args=dict(time_input=time_input), code=js_code))
    time_input.on_change('value', on_time_update)


# add a button widget and configure with the call back
button_run = Button(label='Run', width=200, align="center")
button_run.on_event('button_click', button_run_callback)

# add a button widget and configure with the call back
button_stop = Button(label='Stop', width=200, align = "center")
button_stop.on_event('button_click', button_stop_callback)

# add a button widget and configure with the call back
button_enable_power_calib = Button(label='Enable Power Calib', width=200, align = "center")
button_enable_power_calib.on_event('button_click', button_enable_power_calib_callback)

memory_div = Div(text=get_disk_space(), width=200, align='center')
update_memory_button = Button(label="Refresh Memory", width=200, align='center')
update_memory_button.on_event('button_click', update_memory_callback)

# RPi Status display elements (two lines for stable layout)
if serial_connected:
    rpi_status_line1 = Div(text="V:--V  I:--mA", width=200, align='center', height=20)
    rpi_status_line2 = Div(text="T:--°C  Fan:--RPM", width=200, align='center', height=20)
else:
    rpi_status_line1 = Div(text="<span style='color: red;'>Serial Not</span>", width=200, align='center', height=20)
    rpi_status_line2 = Div(text="<span style='color: red;'>Connected</span>", width=200, align='center', height=20)



# Add CheckboxGroup for Delta OD (deprecated - use display_mode_radio instead)
delta_od_checkbox = CheckboxGroup(
    labels=["Delta OD"], active=[], width=200, align="center"
)
delta_od_checkbox.on_change('active', delta_od_callback)

# Add RadioButtonGroup for Display Mode
display_mode_radio = RadioButtonGroup(
    labels=["Raw Signal", "Delta OD", "HbO (μM)", "Hb (μM)"],
    active=1,  # Default to Delta OD
    width=200,
    align="center"
)
display_mode_radio.on_change('active', display_mode_callback)

# Add TextInput for Path Length
path_length_label = Div(text="Path Length [cm]:", width=100, align="end")
path_length_input = TextInput(value="1.0", width=100)

def path_length_callback(attr, old, new):
    """Callback for path length input"""
    try:
        path_length_value = float(new)
        if path_length_value > 0:
            sm.path_length.buf[:4] = struct.pack('f', path_length_value)
            print(f"Path length updated to: {path_length_value} cm")
        else:
            print("Path length must be positive")
    except ValueError:
        print(f"Invalid path length value: {new}")

path_length_input.on_change('value', path_length_callback)
path_length_row = row(path_length_label, path_length_input, width=200, align="center")

# Add TextInput for DPF (Differential Path Length Factor)
dpf_label = Div(text="DPF:", width=100, align="end")
dpf_input = TextInput(value="1.0", width=100)

def dpf_callback(attr, old, new):
    """Callback for DPF input"""
    try:
        dpf_value = float(new)
        if dpf_value > 0:
            sm.dpf.buf[:4] = struct.pack('f', dpf_value)
            print(f"DPF updated to: {dpf_value}")
        else:
            print("DPF must be positive")
    except ValueError:
        print(f"Invalid DPF value: {new}")

dpf_input.on_change('value', dpf_callback)
dpf_row = row(dpf_label, dpf_input, width=200, align="center")

# Add CheckboxGroup for Low-Pass Filter
lp_filter_checkbox = CheckboxGroup(
    labels=["Enable LP Filter"], active=[], width=200, align="center"
)

def lp_filter_enable_callback(attr, old, new):
    """Callback for LP filter enable checkbox"""
    try:
        if 0 in new:  # Checkbox is checked
            sm.lp_filter_enable.buf[0] = 1
            print("Low-pass filter enabled")
        else:  # Checkbox is unchecked
            sm.lp_filter_enable.buf[0] = 0
            print("Low-pass filter disabled")
    except Exception as e:
        print(f"Error in LP filter enable callback: {e}")

lp_filter_checkbox.on_change('active', lp_filter_enable_callback)

# Add TextInput for LP Cutoff Frequency
lp_cutoff_label = Div(text="LP Cutoff [Hz]:", width=100, align="end")
lp_cutoff_input = TextInput(value="0.5", width=100)

def lp_cutoff_callback(attr, old, new):
    """Callback for LP cutoff frequency input"""
    try:
        cutoff_value = float(new)
        if cutoff_value >= 0:
            sm.lp_cutoff_freq.buf[:4] = struct.pack('f', cutoff_value)
            print(f"LP cutoff frequency updated to: {cutoff_value} Hz")
        else:
            print("LP cutoff must be non-negative")
    except ValueError:
        print(f"Invalid LP cutoff value: {new}")

lp_cutoff_input.on_change('value', lp_cutoff_callback)
lp_cutoff_row = row(lp_cutoff_label, lp_cutoff_input, width=200, align="center")

# Add CheckboxGroup for High-Pass Filter
hp_filter_checkbox = CheckboxGroup(
    labels=["Enable HP Filter"], active=[], width=200, align="center"
)

def hp_filter_enable_callback(attr, old, new):
    """Callback for HP filter enable checkbox"""
    try:
        if 0 in new:  # Checkbox is checked
            sm.hp_filter_enable.buf[0] = 1
            print("High-pass filter enabled")
        else:  # Checkbox is unchecked
            sm.hp_filter_enable.buf[0] = 0
            print("High-pass filter disabled")
    except Exception as e:
        print(f"Error in HP filter enable callback: {e}")

hp_filter_checkbox.on_change('active', hp_filter_enable_callback)

# Add CheckboxGroup for LSL data streaming.
# The frame-count stream (ninjaNIRS_FrameCount) is ALWAYS sent; this only toggles
# the heavier per-channel data stream (ninjaNIRS_Data) used for image reconstruction.
lsl_data_checkbox = CheckboxGroup(
    labels=["Stream data (LSL)"],
    active=[0] if sm.status_shm.buf[sm.STATUS_SHM_IDX['send_lsl_data']] else [],
    width=200, align="center"
)

def lsl_data_stream_callback(attr, old, new):
    """Toggle the ninjaNIRS_Data LSL stream (frame-count stream is unaffected)."""
    try:
        if 0 in new:  # checked
            sm.status_shm.buf[sm.STATUS_SHM_IDX['send_lsl_data']] = 1
            print("LSL data streaming enabled")
        else:         # unchecked
            sm.status_shm.buf[sm.STATUS_SHM_IDX['send_lsl_data']] = 0
            print("LSL data streaming disabled")
    except Exception as e:
        print(f"Error in LSL data stream callback: {e}")

lsl_data_checkbox.on_change('active', lsl_data_stream_callback)

# Add TextInput for HP Cutoff Frequency
hp_cutoff_label = Div(text="HP Cutoff [Hz]:", width=100, align="end")
hp_cutoff_input = TextInput(value="0.01", width=100)

def hp_cutoff_callback(attr, old, new):
    """Callback for HP cutoff frequency input"""
    try:
        cutoff_value = float(new)
        if cutoff_value >= 0:
            sm.hp_cutoff_freq.buf[:4] = struct.pack('f', cutoff_value)
            print(f"HP cutoff frequency updated to: {cutoff_value} Hz")
        else:
            print("HP cutoff must be non-negative")
    except ValueError:
        print(f"Invalid HP cutoff value: {new}")

hp_cutoff_input.on_change('value', hp_cutoff_callback)
hp_cutoff_row = row(hp_cutoff_label, hp_cutoff_input, width=200, align="center")

# Add TextInput for Baseline Cutoff Frequency
baseline_cutoff_label = Div(text="Baseline Cutoff [Hz]:", width=100, align="end")
baseline_cutoff_input = TextInput(value="0.032", width=100)

def baseline_cutoff_callback(attr, old, new):
    """Callback for baseline cutoff frequency input"""
    try:
        cutoff_value = float(new)
        if cutoff_value >= 0:
            sm.baseline_cutoff_freq.buf[:4] = struct.pack('f', cutoff_value)
            print(f"Baseline cutoff frequency set to: {cutoff_value} Hz")
        else:
            print("Baseline cutoff frequency must be non-negative")
    except ValueError:
        print(f"Invalid baseline cutoff frequency: {new}")

baseline_cutoff_input.on_change('value', baseline_cutoff_callback)
baseline_cutoff_row = row(baseline_cutoff_label, baseline_cutoff_input, width=200, align="center")

# Add TextInput for Time Window Length
time_window_label = Div(text="Time Window [s]:", width=100, align="end")
time_window_input = TextInput(value=str(initial_time_window), width=100)
time_window_input.on_change('value', time_window_callback)

time_window_row = row(time_window_label, time_window_input, width=200, align="center")

# Add Select dropdown for IMU selection
imu_select = Select(title="Select IMU:", value="None", options=["None"] + [str(i) for i in range(1, 9)], width=200, align="center")

def imu_select_callback(attr, old, new):
    """Callback for IMU selection dropdown"""
    try:
        if new == "None":
            imu_idx = 255  # Use 255 as a special value to indicate "None"/disabled
        else:
            imu_idx = int(new) - 1  # Convert to 0-based index (1-8 becomes 0-7)
        
        # Update the shared memory with the selected IMU index
        sm.plot_imu_idx.buf[:2] = struct.pack('H', imu_idx)
        print(f"IMU selection changed to: {new} (index: {imu_idx})")
        
    except Exception as e:
        print(f"Error in IMU selection callback: {e}")

imu_select.on_change('value', imu_select_callback)

# Download section components
download_date_select = Select(title="Select Date:", value="", options=[""], width=200, align="center")
download_file_select = Select(title="Select File:", value="", options=[""], width=200, align="center")
download_status_div = Div(text="<span style='color: blue;'>Click refresh to load available dates</span>", width=250, align='center')
download_refresh_button = Button(label="Refresh Dates", width=200, align='center')
download_file_button = Button(label="Download Selected File", width=200, align='center', disabled=True)
download_all_button = Button(label="Download All Files (ZIP)", width=200, align='center', disabled=True)

# Upload to SCC Server components
upload_date_select = Select(title="Select Date to Upload:", value="", options=[""], width=200, align="center")
upload_status_div = Div(text="<span style='color: blue;'>Select a date to upload to SCC server (requires SSH key setup)</span>", width=250, align='center')
upload_scc_button = Button(label="Upload to SCC Server (SSH)", width=200, align='center', disabled=True)

# Check internet connectivity to enable/disable upload button
if is_connected_to_internet():
    upload_scc_button.button_type = "primary"
else:
    upload_scc_button.disabled = True
    upload_status_div.text = "<span style='color: red;'>No internet connection - rsync upload disabled</span>"

# Add CustomJS callbacks directly to download buttons
download_single_js = CustomJS(args=dict(date_select=download_date_select, file_select=download_file_select, status_div=download_status_div), code="""
    const date = date_select.value;
    const filename = file_select.value;
    
    if (date && filename) {
        const download_url = `/api/download/${date}/${filename}`;
        status_div.text = `<span style='color: green;'>Downloading ${filename}...</span>`;
        window.open(download_url, '_blank');
    } else {
        status_div.text = `<span style='color: red;'>Please select both date and file</span>`;
    }
""")

download_bulk_js = CustomJS(args=dict(date_select=download_date_select, status_div=download_status_div), code="""
    const date = date_select.value;
    
    if (date) {
        const download_url = `/api/bulk/${date}`;
        status_div.text = `<span style='color: green;'>Preparing ZIP download for ${date}...</span>`;
        window.open(download_url, '_blank');
    } else {
        status_div.text = `<span style='color: red;'>Please select a date</span>`;
    }
""")

download_file_button.js_on_event('button_click', download_single_js)
download_all_button.js_on_event('button_click', download_bulk_js)

def refresh_dates_callback():
    """Refresh the list of available date folders"""
    try:
        meas_path = "../meas"  # Path relative to bokeh-server/ (meas is at same level as bokeh-server)
        
        if not os.path.exists(meas_path):
            download_status_div.text = "<span style='color: red;'>Meas folder not found</span>"
            download_date_select.options = [""]
            upload_date_select.options = [""]
            return
            
        # Get all directories in meas folder
        date_folders = []
        for item in os.listdir(meas_path):
            item_path = os.path.join(meas_path, item)
            if os.path.isdir(item_path):
                date_folders.append(item)
        
        # Sort dates in reverse order (newest first)
        date_folders.sort(reverse=True)
        
        if date_folders:
            download_date_select.options = [""] + date_folders
            upload_date_select.options = [""] + date_folders
            download_status_div.text = f"<span style='color: green;'>Found {len(date_folders)} date folders</span>"
            if is_connected_to_internet():
                upload_status_div.text = f"<span style='color: green;'>Found {len(date_folders)} date folders - Select one to upload</span>"
            else:
                upload_status_div.text = "<span style='color: red;'>No internet connection - Upload disabled</span>"
        else:
            download_date_select.options = [""]
            upload_date_select.options = [""]
            download_status_div.text = "<span style='color: orange;'>No date folders found in meas directory</span>"
            upload_status_div.text = "<span style='color: orange;'>No date folders found</span>"
            
    except Exception as e:
        download_status_div.text = f"<span style='color: red;'>Error: {str(e)}</span>"
        download_date_select.options = [""]
        upload_date_select.options = [""]

def download_date_callback(attr, old, new):
    """Callback when a date is selected"""
    if new:
        try:
            meas_path = "../meas"
            date_path = os.path.join(meas_path, new)
            
            if os.path.exists(date_path):
                # Get all files in the selected date folder
                files = []
                for item in os.listdir(date_path):
                    item_path = os.path.join(date_path, item)
                    if os.path.isfile(item_path):
                        files.append(item)
                
                if files:
                    files.sort()  # Sort files alphabetically
                    download_file_select.options = [""] + files
                    download_status_div.text = f"<span style='color: green;'>Found {len(files)} files in {new}</span>"
                    download_all_button.disabled = False  # Enable bulk download
                else:
                    download_file_select.options = [""]
                    download_status_div.text = f"<span style='color: orange;'>No files found in {new}</span>"
                    download_all_button.disabled = True
            else:
                download_file_select.options = [""]
                download_status_div.text = f"<span style='color: red;'>Date folder {new} not found</span>"
                download_all_button.disabled = True
                
        except Exception as e:
            download_file_select.options = [""]
            download_status_div.text = f"<span style='color: red;'>Error listing files: {str(e)}</span>"
            download_all_button.disabled = True
    else:
        download_file_select.options = [""]
        download_status_div.text = "<span style='color: blue;'>No date selected</span>"
        download_file_button.disabled = True
        download_all_button.disabled = True

def download_file_callback(attr, old, new):
    """Callback when a file is selected"""
    if new and download_date_select.value:
        download_file_button.disabled = False
        download_status_div.text = f"<span style='color: blue;'>Ready to download: {new}</span>"
    else:
        download_file_button.disabled = True
        if download_date_select.value:
            download_status_div.text = f"<span style='color: blue;'>Select a file to download</span>"

download_refresh_button.on_click(refresh_dates_callback)
download_date_select.on_change('value', download_date_callback)
download_file_select.on_change('value', download_file_callback)

# Upload to SCC Server functionality
def upload_scc_callback():
    """Upload selected date folder to SCC server using rsync"""
    selected_date = upload_date_select.value
    if not selected_date:
        upload_status_div.text = "<span style='color: red;'>Please select a date to upload</span>"
        return
    
    if not is_connected_to_internet():
        upload_status_div.text = "<span style='color: red;'>No internet connection available</span>"
        return
    
    try:
        upload_status_div.text = f"<span style='color: orange;'>Uploading {selected_date} to SCC server...</span>"
        
        import threading
        import subprocess
        import re
        
        def upload_thread():
            try:
                # SCC Server connection details
                hostname = "scc1.bu.edu"
                username = "skura"
                remote_path = "/projectnb/nphfnirs/ninjaNIRSAutoUpload"
                
                # Local path to upload
                local_path = os.path.join("../meas", selected_date)
                
                # Check if rsync is available
                try:
                    subprocess.run(['rsync', '--version'], 
                                 capture_output=True, check=True)
                except (subprocess.CalledProcessError, FileNotFoundError):
                    doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                        "<span style='color: red;'>rsync not available. Please install rsync.</span>"))
                    return

                # Use rsync with SSH key authentication
                doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                    f"<span style='color: orange;'>Using rsync to upload {selected_date}...</span>"))
                
                # Build rsync command
                cmd = [
                    'rsync', 
                    '-avz',           # archive, verbose, compress
                    '--progress',     # show progress
                    '--stats',        # show statistics
                    '--exclude=*.tmp', # exclude temporary files
                    '--exclude=.*',   # exclude hidden files
                    f'{local_path}/', # source (trailing slash important!)
                    f'{username}@{hostname}:{remote_path}/{selected_date}/'
                ]
                
                # Run rsync with real-time output capture
                process = subprocess.Popen(
                    cmd,
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    universal_newlines=True
                )
                
                transferred_files = 0
                for line in iter(process.stdout.readline, ''):
                    line = line.strip()
                    if line:
                        # Parse progress from rsync output
                        if line.endswith('/') or '/' not in line:
                            # File transfer line
                            transferred_files += 1
                            if transferred_files % 10 == 0:  # Update every 10 files
                                doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                                    f"<span style='color: orange;'>Transferred {transferred_files} files...</span>"))
                        elif 'total size is' in line:
                            # Final statistics line
                            size_match = re.search(r'total size is ([\d,]+)', line)
                            if size_match:
                                total_size = size_match.group(1)
                                doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                                    f"<span style='color: orange;'>Transfer complete. Total size: {total_size} bytes</span>"))
                
                process.wait()
                
                if process.returncode == 0:
                    doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                        f"<span style='color: green;'>Successfully uploaded {selected_date} via rsync ({transferred_files} files)</span>"))
                else:
                    doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                        f"<span style='color: red;'>rsync failed with exit code {process.returncode}. Check SSH key setup.</span>"))
                
            except Exception as e:
                # Update status on error
                doc.add_next_tick_callback(lambda: setattr(upload_status_div, 'text', 
                    f"<span style='color: red;'>Upload failed: {str(e)}</span>"))
        
        # Run upload in separate thread to avoid blocking UI
        thread = threading.Thread(target=upload_thread)
        thread.daemon = True
        thread.start()
        
    except Exception as e:
        upload_status_div.text = f"<span style='color: red;'>Upload error: {str(e)}</span>"

def upload_date_callback(attr, old, new):
    """Callback when a date is selected for upload"""
    if new and is_connected_to_internet():
        upload_scc_button.disabled = False
        upload_status_div.text = f"<span style='color: blue;'>Ready to upload {new} to SCC server</span>"
    else:
        upload_scc_button.disabled = True
        if not is_connected_to_internet():
            upload_status_div.text = "<span style='color: red;'>No internet connection</span>"
        else:
            upload_status_div.text = "<span style='color: blue;'>Select a date to upload</span>"

def refresh_upload_dates_callback():
    """Refresh the list of available date folders for upload"""
    try:
        meas_path = "../meas"
        
        if not os.path.exists(meas_path):
            upload_status_div.text = "<span style='color: red;'>Meas folder not found</span>"
            upload_date_select.options = [""]
            return
            
        # Get all directories in meas folder
        date_folders = []
        for item in os.listdir(meas_path):
            item_path = os.path.join(meas_path, item)
            if os.path.isdir(item_path):
                date_folders.append(item)
        
        # Sort dates in reverse order (newest first)
        date_folders.sort(reverse=True)
        
        if date_folders:
            upload_date_select.options = [""] + date_folders
            if is_connected_to_internet():
                upload_status_div.text = f"<span style='color: green;'>Found {len(date_folders)} date folders - Select one to upload</span>"
            else:
                upload_status_div.text = "<span style='color: red;'>No internet connection - Upload disabled</span>"
        else:
            upload_date_select.options = [""]
            upload_status_div.text = "<span style='color: orange;'>No date folders found</span>"
            
    except Exception as e:
        upload_status_div.text = f"<span style='color: red;'>Error: {str(e)}</span>"
        upload_date_select.options = [""]

# Connect upload callbacks
upload_scc_button.on_click(upload_scc_callback)
upload_date_select.on_change('value', upload_date_callback)

power_calib_status_div = Div(text="<span style='color: red;'> </span>", width=250, align='center')

# wavelength_delta_od_row = row(
#     wavelength_radio_button_group,
#     delta_od_checkbox,
#     align="center", # Align the row horizontally
#     width=200 # Give the row a combined width
# )

probe_plot_panel, probe_graph, ml_length, sd_data = probe_plot.gen_probe_plot()
n_srcs = len(sd_data['SD']['SrcPos2D'][0][0])

# this below data will be useful for dark signal plots in power calib window
ml = sd_data['SD']['MeasList'][0][0]
src_pos = sd_data['SD']['SrcPos2D'][0][0]
det_pos = sd_data['SD']['DetPos2D'][0][0]
src_x = src_pos[:, 0]
src_y = src_pos[:, 1]
det_x = det_pos[:, 0]
det_y = det_pos[:, 1]

# Add RadioButtonGroup for Wavelength selection
wavelength_radio_button_group = RadioButtonGroup(labels=[str(sd_data['SD']['Lambda'][0][0][0][0])+'nm', str(sd_data['SD']['Lambda'][0][0][0][1])+'nm'], active=0, width=200, align="center")
wavelength_radio_button_group.on_change('active', wavelength_callback)

n_dets = len(sd_data['SD']['DetPos2D'][0][0])
# def select_callback(attr, old, new):
#     print('node selected')
#     inds = new
#     p.yaxis.axis_label = str(inds)
#     print(f"Selected indices {inds}")

def edge_select_callback(attr, old, inds):
    if inds:
        sm.plot_ml_idx.buf[:2] = struct.pack('H', inds[0])
    p.yaxis.axis_label = str(inds)
    print(f"Selected indices {inds}")

def gen_poor_srcs_dets_axis():

    # Data sources for poor SNR figures
    power_calib_poor_snr_srcs_cds = ColumnDataSource(data=dict(text=[])) # Changed 'indices' to 'text'
    power_calib_poor_snr_dets_cds = ColumnDataSource(data=dict(text=[])) # Changed 'indices' to 'text'

    # Poor SNR figures
    power_calib_poor_snr_srcs = figure(width=250, height=250, title="Poor SNR Sources", y_axis_label="",
                                       y_range=Range1d(0, 10, bounds=(0, 10))) # Removed y-axis label
    power_calib_poor_snr_dets = figure(width=250, height=250, title="Poor SNR Detectors", y_axis_label="",
                                       y_range=Range1d(0, 10, bounds=(0, 10))) # Removed y-axis label

    # Add text glyphs to display the string
    power_calib_poor_snr_srcs.text(x=0.05, y=9.5, text='text', source=power_calib_poor_snr_srcs_cds,
                                   text_align='left', text_baseline='top', text_color='red') # Adjusted y and baseline
    power_calib_poor_snr_dets.text(x=0.05, y=9.5, text='text', source=power_calib_poor_snr_dets_cds,
                                   text_align='left', text_baseline='top', text_color='blue') # Adjusted y and baseline
    power_calib_poor_snr_srcs.xgrid.grid_line_color = None
    power_calib_poor_snr_srcs.xaxis.visible = False
    power_calib_poor_snr_srcs.yaxis.visible = False # Hide y-axis
    power_calib_poor_snr_dets.xgrid.grid_line_color = None
    power_calib_poor_snr_dets.xaxis.visible = False
    power_calib_poor_snr_dets.yaxis.visible = False # Hide y-axis

    return power_calib_poor_snr_srcs, power_calib_poor_snr_dets, power_calib_poor_snr_srcs_cds, power_calib_poor_snr_dets_cds


# probe_graph.node_renderer.data_source.selected.on_change('indices', select_callback)
probe_graph.edge_renderer.data_source.selected.on_change('indices', edge_select_callback)

# put the buttons and plot in a layout and add to the document

# button_panel = column(Spacer(height=100), button_set_date_time, button_run, button_stop,button_run_power_calib, button_stop_power_calib, Spacer(width=500))
# Build button panel with RPi status if serial is connected
button_panel_elements = [
    Spacer(height=100),
    rpi_status_line1,
    rpi_status_line2,
    Spacer(height=20),
    button_set_date_time,
    update_memory_button,
    memory_div,
    button_run,
    button_stop,
    button_enable_power_calib,
    Spacer(height=20),
    wavelength_radio_button_group,
    display_mode_radio,
    path_length_row,
    dpf_row,
    lp_filter_checkbox,
    lp_cutoff_row,
    hp_filter_checkbox,
    hp_cutoff_row,
    baseline_cutoff_row,
    time_window_row,
    imu_select,
    lsl_data_checkbox,
    Spacer(width=500)
]

button_panel = column(*button_panel_elements)
button_signal_level = Button(label="Signal level adjustment", width=200, align='center', disabled=True)
button_run_power_calib = Button(label="Power Calibration", width=200, align='center', disabled=True)
button_noise_estimation = Button(label="Noise Estimation", width=200, align='center', disabled=True)
button_return = Button(label="Return", width=200, align='center', disabled=True)

# --- Intensity ramp controls ---
# min/max are raw 16-bit source power values (0-65535, no formula); steps is the
# number of power values from min to max (inclusive), spaced log or linear per the
# "Log spacing" checkbox; duration is seconds per value. (In log mode, min=0 keeps
# a dark baseline, then log-spaces from 1.)
ramp_min_input = TextInput(title="Min", value="0", width=75)
ramp_max_input = TextInput(title="Max", value="65535", width=75)
ramp_step_input = TextInput(title="Steps", value="8", width=75)
ramp_duration_input = TextInput(title="Dur [s]", value="2", width=60)
ramp_log_checkbox = CheckboxGroup(labels=["Log spacing"], active=[0], width=110, align='center')
button_intensity_ramp = Button(label="Run Intensity Ramp", width=200, align='center', disabled=True)

button_signal_level.on_event('button_click', button_signal_level_callback)
button_run_power_calib.on_event('button_click', button_run_power_calib_callback)
button_noise_estimation.on_event('button_click', button_noise_estimation_callback)
button_intensity_ramp.on_event('button_click', button_intensity_ramp_callback)
button_return.on_event('button_click', button_return_callback)

spacer_top = Spacer(sizing_mode='stretch_height')
spacer_bottom = Spacer(sizing_mode='stretch_height')

# Accelerometer Status
if sm.SYS_STATUS.buf[5] and sm.SYS_STATUS.buf[6]:
    accel_status_div = Div(text="<span style='color: green;'>Acc:Connected IMU:Connected </span>", width=200, align='center') # Initial status, will be updated
elif sm.SYS_STATUS.buf[5]:
    accel_status_div = Div(text="<span style='color: red;'>Acc:Connected IMU:Not connected </span>", width=200, align='center') # Initial status, will be updated
elif sm.SYS_STATUS.buf[6]:
    accel_status_div = Div(text="<span style='color: green;'>Acc:Not Connected IMU:Connected </span>", width=200,
                           align='center')  # Initial status, will be updated
else:
    accel_status_div = Div(text="<span style='color: red;'>Acc:Not Connected IMU:Not connected </span>", width=200, align='center') # Initial status, will be updated

# Checkboxes for Calibration Options
spatial_multiplexing_checkbox = CheckboxGroup(labels=["Spatial Multiplexing"], active=[0], width=200, align='center') # active=[] means unchecked
fast_calib_checkbox = CheckboxGroup(labels=["Fast Power Calibration"], active=[], width=200, align='center') # active=[] means unchecked

# Attach callbacks to checkboxes
spatial_multiplexing_checkbox.on_change('active', spatial_multiplexing_callback)
fast_calib_checkbox.on_change('active', fast_calib_callback)


# SDS Range Input
# sds_range_label = Div(text="SDS range:", width=100, align='end') # Align label to end of its Div
# sds_range_input = TextInput(value="3-15", width=100) # Default value
#
# sds_range_row = row(
#     sds_range_label,
#     sds_range_input,
#     width=250, # Give the row a width
#     align='center' # Center the label and input horizontally within the row
# )
#
# sds_range_input.on_change('value', sds_range_callback)




# Calibration panel label_data_source, node_data_source
power_calib_probe_panel, power_calib_graph, power_calib_labels, power_calib_label_source, power_calib_node_source, power_calib_edge_source = plot_probe_power_calib.gen_probe_plot(sd_data)
# power_calib_button_panel1 = figure( width=250, height=250)
power_calib_button_panel1 = column(spacer_top,
                                   button_signal_level,
                                   button_run_power_calib,
                                   button_noise_estimation,
                                   button_return,
                                   Spacer(height=20),
                                   power_calib_status_div,
                                   spacer_bottom, width=250, height=250, align='center')
# power_calib_button_panel2 = figure( width=250, height=250)
power_calib_button_panel2 = column(
    Spacer(sizing_mode='stretch_height'), # Spacer for vertical centering
    accel_status_div,
    spatial_multiplexing_checkbox,
    fast_calib_checkbox,
    # sds_range_row,
    Spacer(sizing_mode='stretch_height'), # Spacer for vertical centering
    width=250,
    height=250, # Explicit height for this panel container
    align='center' # Center widgets horizontally within this column
)
# power_calib_poor_snr_srcs = figure( width=250, height=250)
# power_calib_poor_snr_dets = figure( width=250, height=250)
power_calib_poor_snr_srcs, power_calib_poor_snr_dets, poor_snr_srcs_cds, poor_snr_dets_cds = gen_poor_srcs_dets_axis()
power_calib_sig_sds = figure( width=333, height=333)
power_calib_dark_level = figure( width=333, height=333)
power_calib_dark_level_ps = figure( width=333, height=333, y_axis_type="log")

power_calib_button_panel = row(power_calib_button_panel1, power_calib_button_panel2)
power_calib_poor_snr_optodes = row(power_calib_poor_snr_srcs, power_calib_poor_snr_dets)
power_calib_bottom_panel = row(power_calib_sig_sds, power_calib_dark_level, power_calib_dark_level_ps)

power_calib_right_top_panel = column(power_calib_button_panel, power_calib_poor_snr_optodes)
power_calib_top_panel = row(power_calib_probe_panel, power_calib_right_top_panel)

# Intensity ramp controls: min / max / step power levels + duration, and the
# button that launches the sweep. Kept on its own row so it does not disturb the
# fixed-height button panels above.
power_calib_ramp_panel = row(
    Div(text="<b>Intensity&nbsp;Ramp</b><br><span style='font-size:85%'>power 0&ndash;65535</span>", width=120, align='center'),
    ramp_min_input,
    ramp_max_input,
    ramp_step_input,
    ramp_duration_input,
    ramp_log_checkbox,
    button_intensity_ramp,
    align='center'
)

power_calib_panel = column(power_calib_top_panel, power_calib_ramp_panel, power_calib_bottom_panel)

# Create a dedicated download panel
download_panel = column(
    Spacer(height=20),
    Div(text="<b>Data Download & Upload</b>", width=600, align='center'),
    Spacer(height=10),
    row(
        # Download section
        column(
            Div(text="<b>Download</b>", width=200, align='center'),
            download_refresh_button,
            download_date_select,
            download_file_select,
            download_file_button,
            download_all_button,
            download_status_div,
            width=200,
            align='center'
        ),
        Spacer(width=50),
        # Upload section
        column(
            Div(text="<b>Upload to SCC Server</b>", width=200, align='center'),
            upload_date_select,
            upload_scc_button,
            upload_status_div,
            width=200,
            align='center'
        ),
        align='center'
    ),
    Spacer(height=20),
    align='center'
)

grid_panel = layout(
        children=[
            [button_panel, probe_plot_panel],
            [p],
            [power_calib_panel],
            [download_panel]
        ],
        align='center'
        #sizing_mode='fixed',
    )

# Create an outer layout to center the grid_panel
outer_layout = column(
    grid_panel,
    sizing_mode='stretch_width', # Make this column fill the width
    align='center' # Center the grid_panel within this column
)

# doc.add_root(grid_panel)
doc.add_root(outer_layout)

# doc.add_root(column(row(column(button_run, button_stop, align='center'), probe_plot_panel, align='center'), p, align='center'))
thread = Thread(target=blocking_task)
thread.start()

# Note: Custom HTTP routes are configured separately for bokeh serve command
# See server_config.py for route configuration

