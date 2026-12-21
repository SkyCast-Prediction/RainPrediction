import os
import sys

os.chdir(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.getcwd())

from semua_kota import main

if __name__ == "__main__":
    main(sys.argv[1:])
