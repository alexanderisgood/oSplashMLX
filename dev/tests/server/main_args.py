from functools import partial

from dev.tests.server_fixtures import main_args as fixture_args

main_args = partial(fixture_args, reply_checkpoint_tokens=1024)
