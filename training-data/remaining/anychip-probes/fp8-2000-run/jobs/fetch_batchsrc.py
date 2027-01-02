#!/usr/bin/env python3
import re
src = open('~/fp8-hammer/fp8bench.cpp').read()
i = src.find('execBatch')
print(src[max(0, i - 200):i + 4200])
