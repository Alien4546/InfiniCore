#pragma once

#include <pybind11/pybind11.h>

#include "infinicore/ops/dist.hpp"

namespace py = pybind11;

namespace infinicore::ops {

inline void bind_dist(py::module &m) {
    m.def("dist",
#if defined(ENABLE_SONGSHAN_OFFLINE)
          [](const infinicore::Tensor &, const infinicore::Tensor &, double) -> infinicore::Tensor {
              PyErr_SetString(PyExc_NotImplementedError, "dist has no C++ implementation in this build");
              throw py::error_already_set();
          },
#else
          &op::dist,
#endif
          py::arg("x1"),
          py::arg("x2"),
          py::arg("p") = 2.0,
          R"doc(p-norm distance between two tensors.)doc");

    m.def("dist_",
#if defined(ENABLE_SONGSHAN_OFFLINE)
          [](infinicore::Tensor, const infinicore::Tensor &, const infinicore::Tensor &, double) {
              PyErr_SetString(PyExc_NotImplementedError, "dist_ has no C++ implementation in this build");
              throw py::error_already_set();
          },
#else
          &op::dist_,
#endif
          py::arg("y"),
          py::arg("x1"),
          py::arg("x2"),
          py::arg("p") = 2.0,
          R"doc(Out variant of dist.)doc");
}

} // namespace infinicore::ops
