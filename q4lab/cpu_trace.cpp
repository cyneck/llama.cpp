// Linux CPU integration fixture. Use the upstream generated DeepSeek2 test model.
// Section GC removes unused GPU tests and the upstream main function.
#define main q4_unused_upstream_main
#include "../tests/test-moe-cache-ops.cpp"
#undef main

struct route {
    int32_t layer, used, count, ids[2];
};

static bool capture(ggml_tensor * t, bool ask, void * data) {
    int layer;
    if (sscanf(t->name, "ffn_moe_argsort-%d", &layer) != 1) {
        return false;
    }
    if (!ask) {
        GGML_ASSERT(t->type == GGML_TYPE_I32 && t->ne[0] >= 2 && t->ne[1] == 1);
        route r{layer, 2, 2, {}};
        ggml_backend_tensor_get(t, r.ids, 0, sizeof(r.ids));
        static_cast<std::vector<route> *>(data)->push_back(r);
    }
    return true;
}

int main(int argc, char ** argv) {
    if (argc != 2) {
        return 1;
    }
    ggml_backend_load_all();
    llama_backend_init();
    auto meta = borrow_model_meta();
    ggml_backend_dev_t cpu[] = { nullptr };
    auto mp = llama_model_default_params();
    mp.devices = cpu;
    mp.load_mtp = true;
    mp.n_gpu_layers = 0;
    llama_model_ptr model(llama_model_init_from_user(meta.get(), set_unbiased_tensor, nullptr, mp));
    if (!model) {
        return 2;
    }
    std::vector<route> routes;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_threads = cp.n_threads_batch = 2;
    cp.cb_eval = capture;
    cp.cb_eval_user_data = &routes;
    llama_context_ptr ctx(llama_init_from_model(model.get(), cp));
    if (!ctx) {
        return 3;
    }
    for (int i = 0; i < 64; ++i) {
        llama_token token = (i*17)%47;
        std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
            llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
        llama_pos pos = i;
        if (!batch || llama_batch_ext_add_token(batch.get(), 0, token) != 0 ||
            !llama_batch_ext_set_pos(batch.get(), 0, &pos) ||
            !llama_batch_ext_set_output_logits(batch.get(), 0, true) ||
            llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
            return 4;
        }
        llama_synchronize(ctx.get());
    }
    fprintf(stderr, "captured %zu routes\n", routes.size());
    if (routes.size()!=256) {
        return 5;
    }
    for (size_t i=0; i<routes.size(); ++i) {
        const auto & r = routes[i];
        if (r.layer!=int(i%4)+1 || r.ids[0]==r.ids[1]) {
            return 6;
        }
        for (int id : r.ids) {
            if (id<0 || id>=64) {
                return 7;
            }
        }
    }
    // MCT1 little-endian, one hypothetical group with three F32 tensors.
    FILE * f = fopen(argv[1], "wb");
    if (!f) {
        return 8;
    }
    const uint32_t header[] = {6,2,1,0,64,4,1,2,3,4};
    const double split[] = {1,1};
    constexpr uint64_t bytes = 128*192*sizeof(float);
    const uint64_t sizes[] = {bytes*3*64*4,bytes*3*64*4,64};
    const uint32_t tensors = 3;
    static_assert(sizeof(route)==20,"unexpected padding");
    fwrite("MCT1",1,4,f);
    fwrite(header,sizeof(header),1,f);
    fwrite(split,sizeof(split),1,f);
    fwrite(sizes,sizeof(sizes),1,f);
    fwrite(&tensors,sizeof(tensors),1,f);
    for (int i=0; i<3; ++i) {
        fwrite(&bytes,sizeof(bytes),1,f);
    }
    fwrite(routes.data(),sizeof(route),routes.size(),f);
    bool failed = ferror(f);
    int status = fclose(f);
    ctx.reset();
    model.reset();
    llama_backend_free();
    return failed || status ? 9 : 0;
}
