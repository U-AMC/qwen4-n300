// What the common.hpp of a program needs from the kernel libraries, for whichever core it is compiled.
#pragma once
#if defined(COMPILE_FOR_BRISC) || defined(COMPILE_FOR_NCRISC)
#include "api/dataflow/dataflow_api.h"
#else
#include "api/compute/common.h"
#endif
