"""The base of the tests' scripted models: a model without an engine."""
from models.model import Model


class FakeModel(Model):
    """A model whose loading and closing do nothing; a subclass scripts its answers.

    The subclass implements answer_batch, and it overrides _do_init
    or _do_close only to count the loads or closes.
    """

    def _do_init(self):
        pass

    def _do_close(self):
        pass
