"""Coverage assertion against the loaded vLLM 0.32 LoRA manager."""


class RolloutWorker:
    def verify_policy_adapter(self, adapter_id, keys):
        from vllm.lora.utils import parse_fine_tuned_lora_name

        manager = self.model_runner.lora_manager._adapter_manager
        adapter = manager.get_adapter(adapter_id)
        if adapter is None or adapter_id not in manager.lora_index_to_id:
            raise ValueError(f"Adapter {adapter_id} is missing from vLLM's active slots")
        mapper = manager.model.hf_to_vllm_mapper.get_rename_mapper()
        expected = {parse_fine_tuned_lora_name(key, mapper)[0] for key in keys}
        available = set()
        for name in manager.modules:
            layer = adapter.get_lora(name)
            if layer is None:
                continue
            if name in manager.packed_modules:
                available.update(part for part, a, b in zip(manager.packed_modules[name], layer.lora_a,
                                                             layer.lora_b, strict=True) if a is not None and b is not None)
            elif layer.lora_a is not None and layer.lora_b is not None:
                available.add(name)
        missing = expected - available
        if len(expected) != 186 or missing or expected != available:
            raise ValueError(f"LoRA target coverage mismatch: {len(expected)} expected, {len(available)} active, "
                             f"missing {sorted(missing)}, extra {sorted(available - expected)}")
        return sorted(available)
