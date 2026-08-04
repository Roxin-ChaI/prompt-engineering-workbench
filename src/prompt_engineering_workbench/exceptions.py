"""Application exception types."""


class PromptEngineeringWorkbenchError(Exception):
    """Base exception for the application."""


class ConfigurationError(PromptEngineeringWorkbenchError):
    """Raised when application configuration is missing or invalid."""


class ExperimentValidationError(PromptEngineeringWorkbenchError):
    """Raised when an experiment definition violates application rules."""
