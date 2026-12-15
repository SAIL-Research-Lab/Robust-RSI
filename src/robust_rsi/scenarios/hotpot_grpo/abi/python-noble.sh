#!/bin/sh
set -eu
exec "$RSI_NOBLE_LOADER" --library-path "$RSI_NOBLE_LIBS" --preload "$RSI_HOTPOT_IO_COMPAT" "$RSI_PORTABLE_PYTHON" -B "$@"
