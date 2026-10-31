# Transcript leakage report (IMPL-P0.2)

Near-duplicate = `rapidfuzz.fuzz.ratio >= 90` on normalized text, within a region. Counts are clips of the right-hand split that have a match in the left-hand split.

## Per split pair

| pair                |   n_right |   exact_dup |   near_dup |   near_dup_pct |
|:--------------------|----------:|------------:|-----------:|---------------:|
| train vs test       |      2132 |           0 |          0 |              0 |
| train vs validation |      2132 |           0 |          0 |              0 |
| validation vs test  |      2132 |           0 |          0 |              0 |

## Train vs test, per region

| region      |   n_right |   exact_dup |   near_dup |   near_dup_pct |
|:------------|----------:|------------:|-----------:|---------------:|
| Barishal    |       101 |           0 |          0 |              0 |
| Chittagong  |       176 |           0 |          0 |              0 |
| Comilla     |        32 |           0 |          0 |              0 |
| Habiganj    |       117 |           0 |          0 |              0 |
| Kishoreganj |       205 |           0 |          0 |              0 |
| Narail      |       186 |           0 |          0 |              0 |
| Narsingdi   |       137 |           0 |          0 |              0 |
| Noakhali    |        28 |           0 |          0 |              0 |
| Rangpur     |       130 |           0 |          0 |              0 |
| Sandwip     |       131 |           0 |          0 |              0 |
| Sylhet      |       762 |           0 |          0 |              0 |
| Tangail     |       127 |           0 |          0 |              0 |

## Rare tokens (appear in at most 3 transcripts)

59055 rare tokens overall; 2133 occur in both train and test.

## Example near-duplicate pairs

