# Metric definitions

Each heading is one retrievable note. No figures here: numbers only come from queries.

## Revenue and sales
Also called sales, turnover, income, net revenue, net sales. SUM(order_items.line_total)
joined to orders, where orders.status = 'completed', dated by orders.order_ts. Refund lines
are negative, so this is already net of refunds. Gross revenue keeps only line_total > 0.
Always join orders: some order_items point at orders that no longer exist.

## Average order value
Also called AOV, basket size, average spend per order. Net revenue of completed orders
divided by the number of those orders: SUM(line_total) / COUNT(DISTINCT order_id).
Never AVG(line_total): that averages line items, not orders.

## Refund and return rate
Also called returns, returned units. Units refunded divided by units sold:
SUM(CASE WHEN quantity < 0 THEN -quantity ELSE 0 END) * 100.0 /
SUM(CASE WHEN quantity > 0 THEN quantity ELSE 0 END), on completed orders. Both sums must
run over the same full set of lines; filtering to refund lines first always gives 100%.

## Units sold
Also called quantity, volume, items sold. SUM(order_items.quantity) on completed orders is
net of returns, because refund lines have negative quantity. For gross units keep only
quantity > 0.

## Unique customers and buyers
Also called people, shoppers, purchasers, users. One person can hold several customer_id
values whose emails differ only in upper or lower case. Count people with
COUNT(DISTINCT LOWER(customers.email)). A buyer has at least one completed order in the period.

## New customers and signups
Also called acquisition, registrations, joined. Count people by customers.signup_date. For a
person with duplicate accounts use the earliest date: MIN(signup_date) grouped by LOWER(email).

## Subscription churn rate
Also called cancellations, attrition, retention, how many subscribers left. Subscriptions
active at the period start that ended during the period, divided by subscriptions active at
the period start. Active at a date: start_date < date AND (end_date IS NULL OR end_date >= date).
Retention is 100% minus churn. Don't divide by all subscriptions ever created.

## Churn reasons
Also called why customers leave, cancellation reasons. Use churn_events.reason, dated by
churn_date, one row per cancelled subscription. The share of a reason is its events divided
by all churn events in the same period and segment.

## Active subscriptions and recurring revenue
Also called MRR, monthly recurring revenue, subscriber count, plans. Active now means
end_date IS NULL. MRR is SUM(monthly_price) over subscriptions active on the date. It is
separate from order revenue: don't add the two.

## Marketing spend and return
Also called ROAS, advertising, ad budget, campaign cost, revenue per marketing dollar.
Spend is SUM(amount * fx_rates.usd_rate) joined on currency; amounts are not all in dollars.
Return is net revenue divided by spend for the same regions and period. Aggregate revenue
and spend separately, then join the two totals.

## Support resolution time
Also called time to resolve, ticket handling time, support speed. Hours between created_ts
and resolved_ts: (julianday(resolved_ts) - julianday(created_ts)) * 24. Use resolved tickets
only; open tickets have resolved_ts NULL.

## Customer satisfaction
Also called CSAT, happiness, survey score. AVG(support_tickets.csat), a 1 to 5 score on
support tickets. It is NULL when the survey wasn't answered, and AVG skips NULLs. It covers
only people who contacted support. It is not NPS, which this database does not have.
