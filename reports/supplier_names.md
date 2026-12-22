# Supplier names

I expected messy supplier names, but the published ones are already close to uniform.

- Cleaning rules (case, punctuation, legal endings such as "Pte Ltd") only bring 6,151 names down to 6,138.
- Fuzzy matching (`token_sort_ratio` in rapidfuzz) finds 3,855 pairs that score 80 or more, 125 of them at 90 or more.
- The high scores are mostly different companies with short, similar names: AECOM Singapore and SECOM Singapore score 93, Aon Singapore and Canon Singapore 93, DP Architects and ID Architects 92.
- Merging is transitive, so mistakes add up. At a cutoff of 80 the largest cluster would hold 178 companies.

A few pairs do look like one supplier, for example "Center for Creative Leadership" with and without "CCL".
