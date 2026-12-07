## Share of errors that stay inside a look-alike group

| Method | Total errors (3 seeds) | Inside a look-alike group | Share |
|---|---|---|---|
| A | 147 | 135 | 92% |
| B | 502 | 183 | 36% |

## Method A: accuracy if look-alike breeds were merged

Exact breed accuracy 81.9% → group-level accuracy 98.5%

## Consistency of method A's errors

- Test images wrong in at least one seed: 63 / 270
- Wrong in all 3 seeds ("hard images"): 35
- Of those hard images, also wrong in all 3 seeds of B: 24
- Hard images by true breed: Eskimo_dog 13, malamute 7, Lhasa 5, Norwich_terrier 3, Norfolk_terrier 3, Siberian_husky 1, Shih-Tzu 1, golden_retriever 1, Labrador_retriever 1

## Per-breed recall (%), mean over 3 seeds

| Breed | A | B | Look-alike group |
|---|---|---|---|
| Eskimo_dog | 20 | 6 | Spitz / sled dogs |
| malamute | 70 | 37 | Spitz / sled dogs |
| Lhasa | 74 | 50 | Small long-haired |
| Norfolk_terrier | 85 | 28 | Small terriers |
| Norwich_terrier | 87 | 58 | Small terriers |
| Shih-Tzu | 90 | 43 | Small long-haired |
| Siberian_husky | 91 | 49 | Spitz / sled dogs |
| Labrador_retriever | 95 | 42 | Retrievers |
| golden_retriever | 95 | 32 | Retrievers |
| pug | 100 | 26 | - |
