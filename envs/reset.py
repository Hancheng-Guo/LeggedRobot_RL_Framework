from collections.abc import Sequence


class ResetRollbackError(RuntimeError):
    """A reset left the environment in a state that cannot be reused."""

    def __init__(
        self,
        message: str,
        errors: Sequence[BaseException],
    ) -> None:

        super().__init__(message)

        self.__cause__ = BaseExceptionGroup(message, errors)
