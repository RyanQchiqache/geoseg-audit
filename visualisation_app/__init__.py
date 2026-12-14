"""Compatibility shim for the relocated visualisation application."""

from apps.visualisation_app import __path__ as _visualisation_path

__path__ = _visualisation_path
