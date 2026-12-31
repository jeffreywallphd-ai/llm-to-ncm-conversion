"""One traversal of original Qwen blocks, with sequential embedded refinements."""

from dataclasses import dataclass, replace
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from ncm_lab.config.architecture import Architecture
from ncm_lab.embedded.geometry import resize, position_features, attention_geometry


class Refinement(nn.Module):
    def __init__(self, hidden, width):
        super().__init__()
        self.down = nn.Linear(hidden, width)
        self.position = nn.Linear(4, width)
        self.network = nn.Sequential(
            nn.LayerNorm(width), nn.Linear(width, 2 * width), nn.SiLU(), nn.Linear(2 * width, width)
        )
        self.up = nn.Linear(width, hidden, bias=False)

    def forward(self, hidden, compact, features, embedding, gate, observer=None, *, relation_residual=None,
                return_bridge=False):
        delta = self.network(self.down(hidden) + compact + self.position(features) + embedding)
        residual = gate * delta
        if relation_residual is not None:
            residual = residual + relation_residual.to(delta)
        bridge = self.up(residual)
        if observer is not None:
            observer(hidden, compact, residual, bridge, gate)
        if return_bridge:
            return hidden + bridge, compact + residual, bridge
        return hidden + bridge, compact + residual


@dataclass
class NativeOutput:
    answer_states: torch.Tensor
    cumulative_codes: tuple
    trace: tuple
    relations: tuple | None = None
    spatial_states: tuple | None = None


class EmbeddedGenerator(nn.Module):
    def __init__(self, backbone, architecture=None):
        super().__init__()
        self.architecture = architecture or Architecture()
        self.backbone = backbone
        config = backbone.config
        if config.model_type != "qwen3" or len(backbone.model.layers) != self.architecture.blocks:
            raise ValueError("native block allocation does not match loaded Qwen")
        if getattr(config, "tie_word_embeddings", False):
            raise ValueError("initial native path requires untied input/output matrices")
        config._attn_implementation = "sdpa"
        config.use_cache = False
        hidden = config.hidden_size
        width = self.architecture.latent_width
        self.queries = nn.Parameter(torch.empty(self.architecture.initial_queries, hidden))
        self.level_embeddings = nn.Parameter(torch.empty(len(self.architecture.resolutions), width))
        self.gates = nn.Parameter(
            torch.full((len(self.architecture.resolutions),), self.architecture.gate_initial)
        )
        self.refinements = nn.ModuleList(
            Refinement(hidden, width) for _ in range(self.architecture.hierarchy_blocks)
        )
        nn.init.normal_(self.queries, std=0.02)
        nn.init.normal_(self.level_embeddings, std=0.02)
        self.phase = "full"
        self.diagnostic_observer = None
        self.geometry_observer = None
        self.native_work_observer = None
        self.relations = None
        self.relation_parser = None
        self.prefix_scan = None
        self.answer_separation = None
        self.spatial_state = None
        self.slot_queries = None
        if self.architecture.answer_separation is not None:
            self.enable_answer_separation(self.architecture.answer_separation)

    def enable_answer_separation(self, mode):
        from ncm_lab.embedded.early_separation import EarlySeparation

        if (self.answer_separation is not None or self.relations is not None or self.prefix_scan is not None
                or self.spatial_state is not None or self.slot_queries is not None):
            raise ValueError("answer separation requires its isolated original hierarchy")
        architecture = replace(self.architecture, answer_separation=mode)
        self.answer_separation = EarlySeparation(mode)
        self.answer_separation.train(self.training)
        self.architecture = architecture

    def enable_prefix_scan(self, spec):
        from ncm_lab.embedded.prefix_scan import PrefixScan

        if (self.prefix_scan is not None or self.relations is not None or self.answer_separation is not None
                or self.spatial_state is not None or self.slot_queries is not None
                or self.architecture.canvas != 8 or len(self.architecture.resolutions) != 32
                or self.architecture.resolutions[-1] != 8):
            raise ValueError("the affine-prefix extension requires its separate physical8 hierarchy")
        self.prefix_scan = PrefixScan(self.backbone.config.hidden_size, spec).to(device=self.queries.device)

    def enable_relations(self, spec=None, tokenizer=None):
        from ncm_lab.embedded.relation_input import RelationParser
        from ncm_lab.embedded.relations import LearnedRelations

        if (self.relations is not None or self.prefix_scan is not None or self.answer_separation is not None
                or self.spatial_state is not None or self.slot_queries is not None
                or self.architecture.canvas != 8
                or self.architecture.latent_width != 384 or len(self.architecture.resolutions) != 32
                or self.architecture.resolutions[-1] != 8):
            raise ValueError("the relation extension requires its exact physical8 hierarchy")
        self.relations = LearnedRelations(spec).to(device=self.queries.device)
        self.relation_parser = RelationParser(tokenizer)

    def enable_spatial_state(self, spec, tokenizer=None):
        from ncm_lab.config.architecture import BLOCK8_RESOLUTIONS
        from ncm_lab.embedded.relation_input import RelationParser
        from ncm_lab.embedded.spatial_state import SpatialState

        if (self.spatial_state is not None or self.relations is not None or self.prefix_scan is not None
                or self.answer_separation is not None
                or (self.architecture.canvas, self.architecture.initial_queries, self.architecture.early_blocks,
                    self.architecture.hierarchy_blocks, self.architecture.late_blocks,
                    self.architecture.latent_width) != (8, 4, 8, 16, 12, 384)
                or self.architecture.resolutions != BLOCK8_RESOLUTIONS):
            raise ValueError("the spatial-state extension requires its isolated physical8 hierarchy")
        module = SpatialState(spec["coefficients"], read=spec["read"]).to(device=self.queries.device)
        if module.specification() != spec:
            raise ValueError("the complete registered spatial-state specification is required")
        module.train(self.training)
        self.spatial_state = module
        self.relation_parser = RelationParser(tokenizer)

    def bind_relation_tokenizer(self, tokenizer):
        if self.relations is not None or self.spatial_state is not None:
            self.relation_parser.tokenizer = tokenizer

    def enable_slot_queries(self, spec):
        from ncm_lab.config.architecture import BLOCK8_RESOLUTIONS
        from ncm_lab.embedded.slot_queries import SlotQueries

        if (not isinstance(spec, dict) or self.slot_queries is not None or self.relations is not None
                or self.prefix_scan is not None
                or self.answer_separation is not None
                or (self.architecture.canvas, self.architecture.initial_queries, self.architecture.early_blocks,
                    self.architecture.hierarchy_blocks, self.architecture.late_blocks,
                    self.architecture.latent_width) != (8, 4, 8, 16, 12, 384)
                or self.architecture.resolutions != BLOCK8_RESOLUTIONS
                or spec.get("hidden_width") != self.backbone.config.hidden_size):
            raise ValueError("slot queries require the registered eight-position hierarchy")
        module = SlotQueries(spec).to(device=self.queries.device)
        module.train(self.training)
        self.slot_queries = module

    def set_phase(self, phase):
        if phase not in {"warmup", "full"}:
            raise ValueError("unknown training phase")
        self.phase = phase
        self.backbone.requires_grad_(phase == "full")
        for name, param in self.named_parameters():
            if not name.startswith("backbone."):
                param.requires_grad_(True)
        if self.spatial_state is not None:
            self.spatial_state.transition.requires_grad_(False)
            self.spatial_state.address.requires_grad_(False)

    def forward(self, prompt_input_ids, prompt_attention_mask, *, return_aux=False):
        return self._forward(prompt_input_ids, prompt_attention_mask, return_aux=return_aux)

    def forward_cached_context(
        self, prompt_input_ids, prompt_attention_mask, prefix_cache, *, return_aux=False
    ):
        """Inference-only native traversal; transient hierarchy KVs never enter the text cache."""
        if (
            self.relations is not None
            or self.spatial_state is not None
            or self.prefix_scan is not None
            or self.answer_separation is not None
            or self.slot_queries is not None
            or self.training
            or torch.is_grad_enabled()
            or prompt_input_ids.shape[0] != 1
            or not bool(prompt_attention_mask.all())
            or prefix_cache.get_seq_length() != prompt_input_ids.shape[1]
        ):
            raise ValueError("cached native forward needs an exact unpadded causal inference prefix")
        from ncm_lab.embedded.cache import ReadOnlyPrefix

        return self._forward(
            prompt_input_ids,
            prompt_attention_mask,
            return_aux=return_aux,
            prefix_cache=ReadOnlyPrefix(prefix_cache),
        )

    def _forward(self, prompt_input_ids, prompt_attention_mask, *, return_aux=False, prefix_cache=None):
        from ncm_lab.embedded.early_separation import validate_geometry

        validate_geometry(self)
        if prompt_input_ids.ndim != 2 or prompt_input_ids.shape != prompt_attention_mask.shape:
            raise ValueError("prompt IDs and mask must have equal [batch,prompt] shape")
        if self.prefix_scan is not None and prefix_cache is not None:
            raise ValueError("the affine-prefix policy requires uncached native inference")
        if self.slot_queries is not None and prefix_cache is not None:
            raise ValueError("slot-query geometry requires uncached native inference")
        dense_slots = self.slot_queries is not None and self.slot_queries.dense()
        separation_mode = None
        if self.answer_separation is not None:
            if prefix_cache is not None:
                raise ValueError("early answer separation requires uncached native inference")
            separation_mode = self.answer_separation.current_mode()
            if self.training and self.answer_separation.diagnostic_active:
                raise ValueError("answer-geometry interventions cannot enter training")
        graphs = None
        if self.relations is not None or self.spatial_state is not None:
            if prefix_cache is not None:
                raise ValueError("the learned-relation policy requires uncached native inference")
            graphs = [self.relation_parser.parse(ids[mask.bool()].detach().cpu().tolist())
                      for ids, mask in zip(prompt_input_ids, prompt_attention_mask, strict=True)]
        prompt_size = prompt_input_ids.shape[1]
        if self.answer_separation is not None:
            self.answer_separation.begin_canvas(prompt_input_ids.shape[0], prompt_size)
        prompt = self.backbone.model.embed_tokens(prompt_input_ids) if prefix_cache is None else None
        answer = self.queries[None].expand(prompt_input_ids.shape[0], -1, -1)
        compact = answer.new_zeros(answer.shape[0], answer.shape[1], self.architecture.latent_width)
        logical_slots = answer.shape[1]
        if dense_slots:
            answer = answer.repeat_interleave(2, dim=1)
            answer = self.slot_queries.port(answer, "entry")
        lengths = prompt_attention_mask.sum(1)
        auxiliary = []
        trace = []
        relation_auxiliary = None
        spatial_auxiliary = None
        for index, layer in enumerate(self.backbone.model.layers):
            if prefix_cache is None:
                hidden = torch.cat([prompt, answer], 1)
                if dense_slots:
                    mask, positions = self.slot_queries.attention(
                        prompt_attention_mask, logical_slots, hidden.dtype
                    )
                elif separation_mode is not None and 8 <= index <= 22:
                    mask, positions = self.answer_separation.attention(
                        prompt_attention_mask, answer.shape[1], hidden.dtype, separation_mode
                    )
                else:
                    mask, positions = attention_geometry(
                        prompt_attention_mask, answer.shape[1], self.architecture.canvas, hidden.dtype
                    )
            else:
                from ncm_lab.embedded.geometry import intervals

                hidden = answer
                left, right = intervals(self.architecture.canvas, answer.shape[1], answer.device)
                positions = lengths[:, None] + ((left + right - 1) // 2)[None]
                mask = hidden.new_zeros(1, 1, answer.shape[1], prompt_size + answer.shape[1])
            rotary = self.backbone.model.rotary_emb(hidden, positions)

            def block(value, module=layer, attention=mask, ids=positions, rope=rotary,
                      observer=self.native_work_observer, block_index=index, source_size=prompt_size):
                if observer is not None:
                    observer(block_index, source_size, value.shape, attention.shape)
                return module(
                    value,
                    attention_mask=attention,
                    position_ids=ids,
                    position_embeddings=rope,
                    use_cache=False,
                    past_key_values=prefix_cache,
                    is_causal=False,
                )

            if self.training and self.architecture.activation_checkpointing:
                hidden = checkpoint(block, hidden, use_reentrant=False)
            else:
                hidden = block(hidden)
            if prefix_cache is None:
                prompt = hidden[:, :prompt_size] * prompt_attention_mask[:, :, None]
                answer = hidden[:, prompt_size:]
            else:
                answer = hidden
            trace.append(
                {
                    "block": index + 1,
                    "answer_positions": answer.shape[1],
                    "sequence_positions": hidden.shape[1],
                }
            )
            if separation_mode is not None and index == 7:
                answer = self.answer_separation.split(answer)
            group = index - self.architecture.early_blocks
            if 0 <= group < self.architecture.hierarchy_blocks:
                for offset in range(2):
                    level = 2 * group + offset
                    slots = self.architecture.resolutions[level]
                    physical_input = answer if self.geometry_observer is not None else None
                    carried = separation_mode is not None and level < 29
                    children = answer[:, -2:] if carried else None
                    dense_before = answer if dense_slots else None
                    mean = self.slot_queries.mean(answer, logical_slots) if dense_slots else None
                    if dense_slots:
                        coarse = mean.to(answer.dtype)
                    else:
                        coarse = self.answer_separation.fold(answer) if carried else answer
                    coarse = resize(coarse, slots, self.architecture.canvas)
                    compact = resize(compact, slots, self.architecture.canvas)
                    if self.answer_separation is not None and level == 29:
                        coarse = self.answer_separation.before_full_resolution(coarse, compact)
                    coarse_input, compact_input = coarse, compact
                    features = position_features(
                        self.architecture.canvas,
                        slots,
                        level,
                        len(self.architecture.resolutions),
                        lengths,
                        answer.dtype,
                    )
                    relation_residual = None
                    if (level == 31 and self.relations is not None
                            and any(graph is not None for graph in graphs)):
                        relation_residual, relation_auxiliary = self.relations(graphs, return_aux=return_aux)
                    if level == 31 and self.spatial_state is not None:
                        relation_residual, spatial_auxiliary = self.spatial_state(graphs, return_aux=return_aux)
                    updated = self.refinements[group](
                        coarse,
                        compact,
                        features,
                        self.level_embeddings[level],
                        self.gates[level],
                        (lambda *args, update=level: self.diagnostic_observer(update, slots, *args))
                        if self.diagnostic_observer is not None
                        else None,
                        relation_residual=relation_residual,
                        return_bridge=carried or dense_slots,
                    )
                    if dense_slots:
                        coarse, compact, bridge = updated
                        answer = self.slot_queries.restore(dense_before, mean, coarse, bridge, slots)
                        logical_slots = slots
                        if level == 29:
                            answer = self.slot_queries.port(answer, "late")
                    elif carried:
                        coarse, compact, bridge = updated
                        answer = torch.cat((coarse[:, :-1], children + bridge[:, -1:]), dim=1)
                    else:
                        answer, compact = updated
                    if self.geometry_observer is not None:
                        self.geometry_observer(level, physical_input, coarse_input, answer,
                                               compact_input, compact, bridge if carried or dense_slots else None)
                if return_aux:
                    auxiliary.append(compact)
        if self.prefix_scan is not None:
            answer = self.prefix_scan(answer)
        if self.answer_separation is not None:
            self.answer_separation.finish_canvas(trace)
        if self.slot_queries is not None:
            self.slot_queries.finish_canvas(trace)
        return NativeOutput(self.backbone.model.norm(answer), tuple(auxiliary), tuple(trace),
                            relation_auxiliary, spatial_auxiliary)

    def parameter_coverage(self):
        return {
            name: {"parameters": p.numel(), "trainable": p.requires_grad}
            for name, p in self.named_parameters()
        }


def from_metadata(metadata, device):
    from transformers import Qwen3Config, Qwen3ForCausalLM

    with torch.device("meta"):
        model = EmbeddedGenerator(
            Qwen3ForCausalLM(Qwen3Config(**metadata["backbone_config"])),
            Architecture(**metadata["architecture"]),
        )
    model.to(dtype=getattr(torch, metadata["dtype"]))
    model.to_empty(device=device)
    from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

    model.backbone.model.rotary_emb = Qwen3RotaryEmbedding(model.backbone.config).to(
        device=device, dtype=getattr(torch, metadata["dtype"])
    )
    if metadata.get("relation_module") is not None:
        model.enable_relations(metadata["relation_module"])
    if metadata.get("prefix_scan") is not None:
        model.enable_prefix_scan(metadata["prefix_scan"])
    if metadata.get("spatial_state") is not None:
        model.enable_spatial_state(metadata["spatial_state"])
    if metadata.get("slot_queries") is not None:
        model.enable_slot_queries(metadata["slot_queries"])
    return model
