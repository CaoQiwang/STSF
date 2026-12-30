#! /bin/bash

echo "train pems04"
python train.py -d pems04 -i 24 -o 24 -m "pems04-24"
python train.py -d pems04 -i 36 -o 36 -m "pems04-36"
python train.py -d pems04 -i 48 -o 48 -m "pems04-48"

echo "train pems08"
python train.py -d pems08 -i 24 -o 24 -m "pems08-24"
python train.py -d pems08 -i 36 -o 36 -m "pems08-36"
python train.py -d pems08 -i 48 -o 48 -m "pems08-48"

echo "train seattle"
python train.py -d seattle -i 24 -o 24 -m "seattle-24"
python train.py -d seattle -i 36 -o 36 -m "seattle-36"
python train.py -d seattle -i 48 -o 48 -m "seattle-48"