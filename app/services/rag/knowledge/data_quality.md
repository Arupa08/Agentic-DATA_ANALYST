# Data-quality rules

Known problems in the source data and how to handle each one.

## Region spellings
Applies to any question by region, country area or territory. regions holds two alternate
spellings as separate rows: id 6 'N. America' is North America (1) and id 7 'APAC' is Asia
Pacific (3). Map first, then group:
CASE region_id WHEN 6 THEN 1 WHEN 7 THEN 3 ELSE region_id END. To filter one region by name,
include both spellings. Region belongs to the customer, not to the order.

## Duplicate customer accounts
Some people have two accounts whose emails differ only in letter case, and their orders are
spread over both. Group by LOWER(email), not customer_id, for anything per person: counts,
lifetime value, repeat purchases, top customers.

## Missing timestamps
Some orders have no date (order_ts NULL) and some tickets have none (created_ts NULL). They can't be placed in
a month or quarter, so leave them out of dated figures and mention it as a caveat. Don't
replace the missing date with a guess.

## Orphaned order lines
Some order_items and support_tickets refer to an order_id that was deleted. An inner join to
orders removes them. Summing order_items without that join overstates revenue.

## Cancelled orders
Cancelled orders keep their line items with positive amounts. Filter orders.status =
'completed' for revenue, units and buyers. Include cancelled orders only when asked for all
orders placed or for a cancellation rate.

## Mixed currencies
marketing_spend.amount is in the row's own currency (US dollars, euros or
Japanese yen: USD, EUR, JPY). Join fx_rates on
currency and multiply by usd_rate before adding. orders are always in USD.

## Data that does not exist
There is no NPS, no website traffic or page views, no inventory or stock, no cost of goods,
no profit or margin, and no employee data. Say the data doesn't contain it. Don't offer a
different metric as if it were the answer.
