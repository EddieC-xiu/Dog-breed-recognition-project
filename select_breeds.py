"""Copy the 10 breeds I use from Images/ into data/."""
import glob, shutil, os

BREEDS = ["Siberian_husky", "malamute", "Eskimo_dog",   # sled dogs
          "Norfolk_terrier", "Norwich_terrier",         # small terriers
          "Shih-Tzu", "Lhasa",                          # small long-hair dogs
          "golden_retriever", "Labrador_retriever",     # retrievers
          "pug"]                                        # easy one

os.makedirs("data", exist_ok=True)
for b in BREEDS:
    matches = glob.glob(f"Images/*-{b}")
    assert len(matches) == 1, f"breed not found: {b} -> {matches}"
    shutil.copytree(matches[0], f"data/{b}", dirs_exist_ok=True)
    print(f"{b:22s} {len(os.listdir(f'data/{b}'))} images")
