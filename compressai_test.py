import os
import sys

# usage: python compressai_test.py <image_path>
# modify the path to compressai accordingly

compressai = "/home/bozhan/repo/compressai/examples/codec.py"

model_list = ["bmshj2018-factorized",
              "bmshj2018-factorized-relu",
              "bmshj2018-hyperprior",
              "mbt2018-mean",
              "mbt2018",
              "cheng2020-anchor",
              "cheng2020-attn"
              ]

model = "bmshj2018-factorized"

os.system(f"python -u {compressai} encode {sys.argv[1]} --model {model} -q 1 --cuda -o {sys.argv[1]}.1.compressai")

os.system(f"python -u {compressai} decode {sys.argv[1]}.1.compressai --cuda -o decomped_1_{sys.argv[1]}")