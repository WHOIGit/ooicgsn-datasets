#! /usr/bin/env python3

import os
import pandas as pd
import argparse
import warnings
warnings.filterwarnings("ignore")

def main(args):

    # Parse out the input arguments
    if args.inpath is None:
        inpath = os.path.abspath(".")
    else:
        inpath = os.path.abspath(args.inpath)

    # Load the files
    array_data = pd.DataFrame()

    for file in sorted(os.listdir(inpath)):
        if file.endswith(".csv"):
            print(f"Merging {file}...")
            filepath = os.path.abspath(inpath + "/" + file)
            data = pd.read_csv(filepath)
            array_data = pd.concat([array_data, data])

    # Clean up the file
    array_data = array_data.drop_duplicates()

    # Save the file
    # Determine where to save the data
    if args.outpath is None:
        outpath = inpath
    else:
        outpath = os.path.abspath(args.outpath)
    # Determine what to save the data as
    if args.name is None:
        fname = "merged.csv"
    else:
        if args.name.endswith(".csv"):
            fname = args.name
        else:
            fname = args.name + ".csv"

    array_data.to_csv(outpath+"/"+fname, index=False)


if __name__ == '__main__':
    # Parse the input arguments
    argParser = argparse.ArgumentParser()
    argParser.add_argument("-i", "--inpath", required=False, help="Directory where files to be merged are. Defaults to current directory.")
    argParser.add_argument("-o", "--outpath", required=False, help="Directory where to save data. Default to inpath.")
    argParser.add_argument("-n", "--name", required=False, help="Filename for merged array data. Default to 'merged'")
    argParser.set_defaults(inpath=None)
    argParser.set_defaults(outpath=None)
    argParser.set_defaults(name=None)
    args = argParser.parse_args()

    # Run the program
    main(args)