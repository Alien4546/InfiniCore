#include "infinicore/ops/cast.hpp"

#include "../../utils.hpp"
#include "infinicore/context/context.hpp"
#include "infinicore/graph/graph.hpp"

#include <functional>
#include <memory>
#include <stdexcept>

#if defined(ENABLE_SONGSHAN_NT_CAST)
#include <cstdint>
#include <cstdlib>
#include <dlfcn.h>
#include <ninetoothed.h>
#include <string>
#endif

#if defined(ENABLE_ATEN)
#include "infinicore/adaptor/aten_adaptor.hpp"
#endif

namespace infinicore::op {
namespace {

class DeferredGraphOperator final : public graph::GraphOperator {
public:
    explicit DeferredGraphOperator(std::function<void()> runner)
        : runner_(std::move(runner)) {}

    void run() const override { runner_(); }

private:
    std::function<void()> runner_;
};

void record_or_run(std::function<void()> runner) {
    auto op = std::make_shared<DeferredGraphOperator>(std::move(runner));
    if (context::isGraphRecording()) {
        context::addGraphOperator(op);
    } else {
        op->run();
    }
}

#if defined(ENABLE_SONGSHAN_NT_CAST)
using NtCastLaunch = NineToothedResult (*)(NineToothedStream, NineToothedTensor, NineToothedTensor);

struct NtCastKernels {
    NtCastLaunch f32_to_bf16;
    NtCastLaunch bf16_to_f32;
};

const NtCastKernels &load_nt_cast_kernels() {
    static const auto kernels = [] {
        const auto *library_path = std::getenv("SONGSHAN_NT_CAST_LIBRARY");
        if (!library_path || !*library_path) {
            throw std::runtime_error("Set SONGSHAN_NT_CAST_LIBRARY to the built NineToothed CAST library");
        }
        auto *library = dlopen(library_path, RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            const auto *error = dlerror();
            throw std::runtime_error(std::string("NineToothed CAST dlopen failed: ") + (error ? error : library_path));
        }
        auto f32_to_bf16 = reinterpret_cast<NtCastLaunch>(dlsym(library, "launch_h3_nt_cast_f32_bf16"));
        auto bf16_to_f32 = reinterpret_cast<NtCastLaunch>(dlsym(library, "launch_h3_nt_cast_bf16_f32"));
        if (!f32_to_bf16 || !bf16_to_f32) {
            dlclose(library);
            throw std::runtime_error("NineToothed CAST library is missing a launch symbol");
        }
        // Retain the module for the lifetime of the cached launchers.
        return NtCastKernels{f32_to_bf16, bf16_to_f32};
    }();
    return kernels;
}

void run_nt_cast(Tensor out, const Tensor &in) {
    if (out->numel() == 0) {
        return;
    }
    if (!out->is_contiguous() || !in->is_contiguous()) {
        throw std::runtime_error("NineToothed CAST requires contiguous tensors");
    }
    if ((reinterpret_cast<std::uintptr_t>(out->data()) & 15) || (reinterpret_cast<std::uintptr_t>(in->data()) & 15)) {
        throw std::runtime_error("NineToothed CAST requires 16-byte aligned tensors");
    }
    const bool to_bf16 = in->dtype() == DataType::F32 && out->dtype() == DataType::BF16;
    const bool to_f32 = in->dtype() == DataType::BF16 && out->dtype() == DataType::F32;
    if (!to_bf16 && !to_f32) {
        throw std::runtime_error("NineToothed CAST supports FP32/BF16 conversions only");
    }

    const auto &kernels = load_nt_cast_kernels();
    auto launch = to_bf16 ? kernels.f32_to_bf16 : kernels.bf16_to_f32;
    std::uint64_t shape[1] = {out->numel()};
    std::int64_t strides[1] = {1};
    NineToothedTensor output{out->data(), shape, strides};
    NineToothedTensor input{const_cast<void *>(static_cast<const void *>(in->data())), shape, strides};
    const auto status = launch(reinterpret_cast<NineToothedStream>(context::getStream()), output, input);
    if (status != 0) {
        throw std::runtime_error("NineToothed CAST launch failed: " + std::to_string(status));
    }
}
#endif

void run_cast(Tensor out, const Tensor &in) {
#if defined(ENABLE_SONGSHAN_NT_CAST)
    if (out->dtype() == in->dtype()) {
        out->copy_from(in);
        return;
    }
    if (out->device().getType() == Device::Type::HYGON) {
        run_nt_cast(out, in);
        return;
    }
#endif
#if defined(ENABLE_ATEN)
    adaptor::set_aten_stream_to_infinicore();
    auto output_at = adaptor::to_aten_tensor(out);
    const auto input_at = adaptor::to_aten_tensor(in);
    output_at.copy_(input_at);
#else
    throw std::runtime_error("cast_ requires ATen");
#endif
}

} // namespace

void cast_(Tensor out, const Tensor &in) {
    if (!out || !in || out->shape() != in->shape()) {
        throw std::runtime_error("cast_ expects equal non-empty shapes");
    }
    INFINICORE_ASSERT_TENSORS_SAME_DEVICE(out, in);
    record_or_run([out, in] { run_cast(out, in); });
}

} // namespace infinicore::op
