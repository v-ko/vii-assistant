import secrets

# Only vii's own phone page gets this token, so other local programs and web pages cannot call
# the phone routes. It changes at each vii start.
PAGE_TOKEN = secrets.token_urlsafe(32)
