
import urllib.request
import io
import gzip
import numpy as np

amino_lookup = {"A":1, "C":2, "D":3, "E":4, "F":5, "G":6, "H":7,
                "I":8, "K":9, "L":10, "M":11, "N":12, "P":13,
                "Q":14, "R":15, "S":16, "T":17, "V":18, "W":19,
                "Y":20, "0": -1}

label_lookup = {"C": 1, "H": 2, "E": 3}


def load_dataset():
    gh_url = 'https://github.com/SRavit1/CNN-Protein-Secondary-Structure-Prediction/raw/master/ModifiedSSData1.gz'
    response = urllib.request.urlopen(gh_url)
    compressed_file = io.BytesIO(response.read())
    decompressed_file = gzip.GzipFile(fileobj=compressed_file)
    contents = decompressed_file.read().decode()

    contents_array = np.array(contents.splitlines())
    num = len(contents_array)

    features = np.zeros((num, 11, 20))
    labels = np.zeros((num, 3))

    for i in range(num):
        sample = contents_array[i]
        x = sample.split(":")[0]
        for j in range(len(x)):
            aa_number = amino_lookup.get(x[j]) - 1
            if aa_number >= 0:
                features[i, j, aa_number] = 1
        y = sample.split(":")[1]
        y = label_lookup.get(y, 0)
        labels[i, y-1] = 1

    cutoff = 400000
    return (features[:cutoff], labels[:cutoff],
            features[cutoff:], labels[cutoff:])
