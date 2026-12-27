# Data directory

Downloaded competition files belong under raw/original/ and are excluded by the repository .gitignore.

Do not commit:
- original CSV files;
- extracted raw data;
- interim or processed row-level datasets;
- row-level OOF or test predictions;
- model binaries.

Do commit:
- manifest.template.yaml;
- code that creates metadata manifests;
- schemas and aggregate audit summaries that do not expose restricted row-level data.

After downloading the official files, copy manifest.template.yaml to the ignored local file manifest.local.yaml and populate actual sizes, SHA-256 hashes, row counts, column counts, and retrieval metadata.
