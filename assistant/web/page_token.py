import secrets

# Only vii's own web pages get PAGE_TOKEN, so other local programs and web pages cannot call
# the local routes. It changes at each vii start.
PAGE_TOKEN = secrets.token_urlsafe(32)

# Only vii's desktop /sessions/ WebEngineViews get DESKTOP_CHAT_TOKEN (never /phone-link/),
# gating desktop-only window control & external launcher RPCs away from paired phones.
DESKTOP_CHAT_TOKEN = secrets.token_urlsafe(32)
