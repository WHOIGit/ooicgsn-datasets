#!/usr/bin/env python
# -*- coding: utf-8 -*-

import dateutil.parser as parser
import os
import pandas as pd
import pytz
import glob

from ooi_data_explorations.common import get_annotations, load_kdata, add_annotation_qc_flags
from ooi_data_explorations.combine_data import combine_datasets
from ooi_data_explorations.uncabled.process_ctdbp import ctdbp_datalogger, ctdbp_instrument
from ooi_data_explorations.qartod.qc_processing import process_gross_range, process_climatology, inputs, \
    ANNO_HEADER, CLM_HEADER, GR_HEADER
from ooinet import M2M



def combine_delivery_methods(site, node, sensor, resample_time):
    """
    Takes the downloaded data from each of the three data delivery methods for
    the uncabled CTD (CTDBP), and combines each of them into a single, merged
    xarray data set.

    :param site: Site designator, extracted from the first part of the
        reference designator
    :param node: Node designator, extracted from the second part of the
        reference designator
    :param sensor: Sensor designator, extracted from the third and fourth part
        of the reference designator
    :param resample_time: The time in minutes to resample the merged dataset to
    :return merged: the merged CTDBP data stream resampled to the specified time
        record
    """
    # download the telemetered data and re-process it to create a more useful and coherent data set
    refdes = "-".join((site, node, sensor))
    #tag = '.*CTDBP.*\\.nc$'
    try:
        telem = load_kdata(site, node, sensor, 'telemetered', 'ctdbp_cdef_dcl_instrument', tag=f'*{refdes}*.nc')
        # Swap the dcl timestamp for the internal instrument timestamp
        telem = telem.drop_vars(["dcl_controller_timestamp"])
        telem["dcl_controller_timestamp"] = telem["time"]
        telem["time"] = telem["internal_timestamp"]
        # Process the data
        telem = ctdbp_datalogger(telem)
    except:
        telem = None      

    # download the recovered host data and re-process it to create a more useful and coherent data set
    try:
        load_kdata(site, node, sensor, 'recovered_host', 'ctdbp_cdef_dcl_instrument_recovered', tag=f'*{refdes}*.nc')
        # Swap the dcl timestamp for the internal instrument timestamp
        rhost = telem.drop_vars(["dcl_controller_timestamp"])
        rhost["dcl_controller_timestamp"] = rhost["time"]
        rhost["time"] = telem["internal_timestamp"]
        # Process the data
        rhost = ctdbp_datalogger(rhost)
    except:
        rhost = None

    # download the recovered instrument data and re-process it to create a more useful and coherent data set
    try:
        rinst = load_kdata(site, node, sensor, 'recovered_inst', 'ctdbp_cdef_instrument_recovered', tag=f'*{refdes}*.nc')
        rinst = ctdbp_instrument(rinst)
    except:
        rinst = None

    # combine the three datasets into a single, merged time series resampled to a 3-hour interval time series
    merged = combine_datasets(telem, rhost, rinst, resample_time)

    return merged


def get_datasets():
    # Try to load the CGSN DOSTA datasets
    try:
        datasets = pd.read_csv("../data/CTDBP_datasets.csv")
    # If they haven't been downloaded yet
    except:
        print("Downloading Dataset list...")
        datasets = M2M.search_datasets(instrument="CTDBP", English_names=True)
        # Filter for the CGSN datasets - the array name with start with either CP, GA, GI, GP, or GS
        cgsn = datasets["array"].apply(lambda x: True if x.startswith(("CP","GA","GI","GP","GS")) else False)
        datasets = datasets[cgsn]
        # Save the datasets
        datasets.to_csv("../data/CTDBP_datasets.csv", index=False)
    
    return datasets
        

def check_for_data(refdes):
    """Checks for if a given dataset has been downloaded and processed"""
    files = glob.glob('../data' + '/' + f'*{refdes}*.merged.nc')
    if len(files) == 0:
        return False
    else:
        return True

def main():
    """Harvest the CGSN CTDBP data, reprocess, and save"""
    
    # First, load the CTDBP datasets
    datasets = get_datasets()
    
    # Filter out the mobile assets
    moas = datasets["array"].apply(lambda x: True if "MOAS" in x else False)
    datasets = datasets[~moas]
    
    # Next, get the reference designators
    reference_designators = sorted(datasets["refdes"])
    
    # Iterate through each reference designator, and if it has already been 
    for refdes in reference_designators:
        # Check if it has already been downloaded and processed
        if check_for_data(refdes):
            print(f'{refdes} has already been downloaded and processed')
        else:
            print(f'Downloading and processing {refdes}...')
            site, node, sensor = refdes.split('-', 2)
            merged = combine_delivery_methods(site, node, sensor, 180)
            
            # Save the merged data
            merged.to_netcdf(f"../data/{refdes}.merged.nc", format='netcdf4', engine='h5netcdf')
            

if __name__=='__main__':
    main()