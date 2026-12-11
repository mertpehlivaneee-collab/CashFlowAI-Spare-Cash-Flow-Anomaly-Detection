# Data Included

`validation_sample.parquet` is a pseudonymized, dashboard-ready sample drawn
from the frozen validation feature table used to evaluate the spare anomaly
model.

- 5,000 customers;
- eight final validation origins per customer;
- 40,000 customer-week rows;
- no original customer identifiers;
- actual target values, recent median/IQR, anomaly probability and alert
  status.

## Source files used

The spare model reused the frozen prepared features derived from:

- `customers.parquet` for the Private-customer research population;
- `transactions.parquet` for weekly credit, debit and net cash-flow
  aggregation.

The other financial-product Parquet files in the LabX export were not used,
were not joined, and do not require conversion for this project.

The full 6.35-million-row training feature table is intentionally not included
because it is unnecessary for running the delivered dashboard. The trained
model and its exact 64-feature schema are included under `02_Model`.
