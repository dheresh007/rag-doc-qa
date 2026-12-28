# Reporting API Guide

## Authentication

All requests to the reporting service require an API key sent in the X-Api-Key header. Keys are issued per environment from the developer console and can be rotated without downtime by creating a second key before revoking the first. Requests without a valid key receive a 401 response.

## Rate limiting

The reporting service allows six hundred requests per minute per API key. When the limit is exceeded, the service returns HTTP 429 with a Retry-After header indicating how many seconds to wait before retrying. Clients should implement exponential backoff with jitter rather than retrying immediately. Burst traffic above the limit for more than five minutes triggers an alert to the owning team.

## Pagination

List endpoints use cursor-based pagination. The response includes a next_cursor field; pass it back as the cursor query parameter to fetch the following page. Page size defaults to fifty records and can be raised to a maximum of two hundred. Cursors expire after one hour.

## Data freshness

Report data is refreshed every fifteen minutes from the warehouse. Queries against the most recent hour may return partial results while the refresh is running. The generated_at field in every response shows when the underlying data was last refreshed.
