.. NOTE: we use cross-references to highlight new functions and classes.
   Please follow the examples below, so the changelog page will have a link to
   the function/class documentation.

.. NOTE: there are 3 separate sections for changes, based on type:
   - "Enhancements" for new features
   - "Bugs" for bug fixes
   - "API changes" for backward-incompatible changes

.. NOTE: You can use the :pr:`xx` and :issue:`xx` role to x-ref to a GitHub PR
   or issue from this project.

:hide-toc:

.. include:: ./authors.inc

.. _latest:

Version 1.16.0
==============

- Build a single ``py3-none`` wheel per platform, compatible with every CPython version ``>=3.11``, including free-threaded builds, and test on Python ``3.15`` and ``3.15t`` (:pr:`609` by `Mathieu Scheltienne`_)
- Avoid copying discarded samples and timestamps when :class:`~mne_lsl.stream.StreamLSL` updates its acquisition buffer (:pr:`619` by `Mark Colley`_)
