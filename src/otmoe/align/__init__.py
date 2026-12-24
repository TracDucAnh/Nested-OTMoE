"""Stage 1 of the clean protocol: task-free alignment on the shared alignment set.

Every trained arm optimizes its own published objective on exactly the same items, with the same LoRA
(attention + FFN, all layers, routers frozen), optimizer, schedule and number of steps.

    cpt               continued pre-training on the same target sentences (reference: "more multilingual data")
    afp               Li et al. (NAACL 2024): contrastive on layer 1 + cross-lingual instruction following
    sara              Dong et al. (Findings ACL 2026): JS between target and English routing profiles + LM
    router_align      Bandarkar et al. (arXiv 2026): KL between the English and target routing profiles (middle
                      layers) + LM, the released code's objective
    hidden_ot         Dinh et al. (EMNLP 2026): Sinkhorn OT between hidden states of the target and English,
                      plus an English-preservation term; run here BEFORE fine-tuning (the paper fine-tunes first)
    nested_otmoe      main method
    nested_otmoe_en   ablation: Nested-OTMoE with the anchor fixed to English
"""

ALIGN_METHODS = ("cpt", "afp", "sara", "router_align", "hidden_ot", "nested_otmoe", "nested_otmoe_en")
