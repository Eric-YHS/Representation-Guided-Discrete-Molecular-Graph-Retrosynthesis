2025-09-22 Run 1 — 基线打分列
[Score: frequency] 
Top-1   : accuracy=56.77%
Top-3   : accuracy=72.73%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%

[Score: score] （反应物嵌入相似度：最终一步预测的反应物嵌入与目标产物PCA嵌入的余弦相似度）
Top-1   : accuracy=33.33%
Top-3   : accuracy=56.57%
Top-5   : accuracy=67.68%
Top-10  : accuracy=74.55%

[Score: score_original] （原始反应物嵌入相似度：与score相同，最终一步预测的反应物嵌入与目标产物PCA嵌入的余弦相似度）
Top-1   : accuracy=33.33%
Top-3   : accuracy=56.57%
Top-5   : accuracy=67.68%
Top-10  : accuracy=74.55%

[Score: score_A_prod_alignment] （产物对齐相似度：最终一步预测的产物嵌入与目标产物PCA嵌入的余弦相似度）
Top-1   : accuracy=37.37%
Top-3   : accuracy=64.04%
Top-5   : accuracy=71.11%
Top-10  : accuracy=76.36%

[Score: score_B_internal_consistency] （内部一致性：最终一步预测的产物嵌入与反应物嵌入之间的余弦相似度，衡量预测的内部逻辑一致性）
Top-1   : accuracy=29.90%
Top-3   : accuracy=56.57%
Top-5   : accuracy=68.28%
Top-10  : accuracy=74.75%

[Score: score_traj_avg] （轨迹平均相似度：整条轨迹上反应物嵌入对产物嵌入的平均余弦相似度）
Top-1   : accuracy=33.94%
Top-3   : accuracy=57.37%
Top-5   : accuracy=67.88%
Top-10  : accuracy=74.75%

[Score: score_traj_max] （轨迹最大相似度：整条轨迹上反应物嵌入对产物嵌入的最大余弦相似度）
Top-1   : accuracy=31.72%
Top-3   : accuracy=55.56%
Top-5   : accuracy=65.66%
Top-10  : accuracy=74.75%

[Score: score_traj_last] （轨迹最后一步相似度：整条轨迹上反应物嵌入对产物嵌入的最后一步余弦相似度）
Top-1   : accuracy=50.91%
Top-3   : accuracy=70.51%
Top-5   : accuracy=73.94%
Top-10  : accuracy=77.98%

[Score: score_traj_tailmean_5] （轨迹末尾5步平均相似度：轨迹末尾5步内反应物相似度的均值）
Top-1   : accuracy=50.51%
Top-3   : accuracy=70.51%
Top-5   : accuracy=74.14%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmax_5] （轨迹末尾5步最大相似度：轨迹末尾5步内反应物相似度的最大值）
Top-1   : accuracy=50.91%
Top-3   : accuracy=70.51%
Top-5   : accuracy=73.94%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmean_10] （轨迹末尾10步平均相似度：轨迹末尾10步内反应物相似度的均值）
Top-1   : accuracy=50.91%
Top-3   : accuracy=70.51%
Top-5   : accuracy=74.14%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmax_10] （轨迹末尾10步最大相似度：轨迹末尾10步内反应物相似度的最大值）
Top-1   : accuracy=51.31%
Top-3   : accuracy=70.51%
Top-5   : accuracy=74.14%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmean_20] （轨迹末尾20步平均相似度：轨迹末尾20步内反应物相似度的均值）
Top-1   : accuracy=48.08%
Top-3   : accuracy=70.51%
Top-5   : accuracy=74.55%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmax_20] （轨迹末尾20步最大相似度：轨迹末尾20步内反应物相似度的最大值）
Top-1   : accuracy=49.29%
Top-3   : accuracy=70.51%
Top-5   : accuracy=74.34%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmean_50] （轨迹末尾50步平均相似度：轨迹末尾50步内反应物相似度的均值）
Top-1   : accuracy=42.22%
Top-3   : accuracy=65.86%
Top-5   : accuracy=71.72%
Top-10  : accuracy=77.78%

[Score: score_traj_tailmax_50] （轨迹末尾50步最大相似度：轨迹末尾50步内反应物相似度的最大值）
Top-1   : accuracy=44.44%
Top-3   : accuracy=67.07%
Top-5   : accuracy=73.94%
Top-10  : accuracy=78.18%

[Score: score_traj_tailmean_100] （轨迹末尾100步平均相似度：轨迹末尾100步内反应物相似度的均值）
Top-1   : accuracy=38.99%
Top-3   : accuracy=61.41%
Top-5   : accuracy=68.69%
Top-10  : accuracy=76.16%

[Score: score_traj_tailmax_100] （轨迹末尾100步最大相似度：轨迹末尾100步内反应物相似度的最大值）
Top-1   : accuracy=41.41%
Top-3   : accuracy=62.63%
Top-5   : accuracy=69.49%
Top-10  : accuracy=77.58%

[Score: score_traj_decay_mean_90] （轨迹指数衰减平均90%：对轨迹相似度按0.90衰减因子加权得到的指数加权平均）
Top-1   : accuracy=36.36%
Top-3   : accuracy=59.19%
Top-5   : accuracy=66.26%
Top-10  : accuracy=75.96%

[Score: score_traj_decay_mean_95] （轨迹指数衰减平均95%：对轨迹相似度按0.95衰减因子加权得到的指数加权平均）
Top-1   : accuracy=32.12%
Top-3   : accuracy=57.17%
Top-5   : accuracy=65.66%
Top-10  : accuracy=75.56%
2025-09-23 Run 2 — 拓展特征与组合打分
[Score: combo_freq_tailmax10_boost_035] （频率+末尾10步最大值：frequency_prob×[1+0.35×(末尾10步最大相似度归一化值-0.5)]）
Top-1   : accuracy=56.97%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_trajlast_geom_08_02] （频率+轨迹最后步几何平均：0.8×frequency_prob与0.2×轨迹最后步相似度的几何平均）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_prodalign_geom_08_02] （频率+产物对齐几何平均：0.8×frequency_prob与0.2×预测产物与目标产物相似度的几何平均）
Top-1   : accuracy=55.96%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.38%

[Score: combo_freq_simlast50max_lin_08_02] （频率+末50步最大值线性组合：0.8×frequency_prob + 0.2×末50步最大相似度的线性加权）
Top-1   : accuracy=54.75%
Top-3   : accuracy=72.93%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.18%

[Score: combo_laststep_norm] （最后步归一化：在同一产物候选内对末步相似度做最小-最大归一化后的数值）
Top-1   : accuracy=50.91%
Top-3   : accuracy=70.30%
Top-5   : accuracy=74.14%
Top-10  : accuracy=77.98%

[Score: combo_tailmax10_norm] （末尾10步最大值归一化：在同一产物候选内对末尾10步最大相似度做最小-最大归一化后的数值）
Top-1   : accuracy=51.72%
Top-3   : accuracy=70.30%
Top-5   : accuracy=74.34%
Top-10  : accuracy=77.78%

[Score: fusion_rank_sum] ascending=True （排名融合：frequency_prob 与 sim_last50_prob_tau0.1 的排名求和，越小越好）
Top-1   : accuracy=49.09%
Top-3   : accuracy=66.67%
Top-5   : accuracy=73.33%
Top-10  : accuracy=77.37%

2025-09-23 Run 3 — Aggressive Gate/Entropy Variant

[Score: combo_freq_laststep_gate_08] （频率+最后步门控：当最后步相似度≥0.8时，将frequency_prob乘以1.2，否则不变）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_tailmax10_gate_08] （频率+末尾10步最大值门控：当末尾10步最大相似度≥0.8时，将frequency_prob乘以1.2，否则不变）
Top-1   : accuracy=56.97%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_laststep_diff_gate] （频率+最后步差异门控：当最后步相似度与平均值差异较大时进行额外加权）
Top-1   : accuracy=57.17%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_laststep_mix_08] （频率+最后步混合：当末步相似度归一化值≥0.8时，在frequency_prob基础上额外加0.1×末步相似度，否则保持原频率）
Top-1   : accuracy=57.37%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.59%

[Score: combo_freq_tailmax10_mix_08] （频率+末尾10步最大值混合：当末尾10步最大相似度归一化值≥0.8时，在frequency_prob基础上额外加0.1×末尾10步最大相似度，否则保持原频率）
Top-1   : accuracy=56.77%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%

[Score: combo_freq_prodalign_lin_08_02] （频率+产物对齐线性组合：0.8×frequency_prob + 0.2×预测产物与目标产物相似度）
Top-1   : accuracy=56.57%
Top-3   : accuracy=73.74%
Top-5   : accuracy=76.57%
Top-10  : accuracy=77.98%

[Score: combo_freq_laststep_power_05] （频率×最后步幂次：frequency_prob×[1+0.5×(末步相似度归一化值)^2]）
Top-1   : accuracy=57.58%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_laststep_penalty_06] （频率+最后步惩罚：若末步相似度归一化值<0.6，则将frequency_prob乘以0.65，否则保持不变）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.33%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_entropy_mix] （频率+熵混合：根据频率分布的熵值动态调整频率概率与相似度的权重）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_entropy_scaled] （频率+熵缩放：使用熵值对频率概率进行缩放调整）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%
2025-09-23 Run 4 —— 多指标纵向对比


[Score: sim_last50_var] （末50步相似度方差：轨迹末尾50步相似度的方差，反映相似度变化程度）
Top-1 : accuracy=47.07%
Top-3 : accuracy=69.90%
Top-5 : accuracy=73.94%
Top-10 : accuracy=78.18%

[Score: frequency_softmax_tau2] （频率softmax温度2：对frequency_count使用温度τ=2的softmax归一化）
Top-1 : accuracy=57.37%
Top-3 : accuracy=73.13%
Top-5 : accuracy=76.16%
Top-10 : accuracy=78.59%


[Score: frequency_entropy] （频率熵：同一产物下frequency_prob的信息熵，值越低表示分布越集中）
Top-1 : accuracy=50.91%
Top-3 : accuracy=70.71%
Top-5 : accuracy=74.34%
Top-10 : accuracy=77.98%

[Score: sim_last50_prob_tau0.1] （末50步相似度概率：末50步平均相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=36.97%
Top-3 : accuracy=58.18%
Top-5 : accuracy=67.07%
Top-10 : accuracy=74.55%

[Score: sim_predprod_targetprod_prob_tau0.1] （预测产物-目标产物相似度概率：相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=38.59%
Top-3 : accuracy=63.03%
Top-5 : accuracy=70.91%
Top-10 : accuracy=76.57%

[Score: sim_predreact_predprod_prob_tau0.1] （预测反应物-预测产物相似度概率：相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=30.51%
Top-3 : accuracy=56.97%
Top-5 : accuracy=68.48%
Top-10 : accuracy=74.75%

[Score: sim_traj_avg_prob_tau0.1] （轨迹平均相似度概率：轨迹平均相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=33.54%
Top-3 : accuracy=56.77%
Top-5 : accuracy=67.68%
Top-10 : accuracy=74.75%

[Score: sim_react_prod_final_prob_tau0.1] （反应物-产物最终相似度概率：相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=33.54%
Top-3 : accuracy=56.16%
Top-5 : accuracy=67.68%
Top-10 : accuracy=74.75%

[Score: sim_last50_max_prob_tau0.1] （末50步最大相似度概率：末50步最大相似度经过温度0.1的softmax归一化概率）
Top-1 : accuracy=47.27%
Top-3 : accuracy=68.89%
Top-5 : accuracy=74.14%
Top-10 : accuracy=78.18%

[Score: fusion_geomean_lambda80] （几何平均融合λ=0.8：频率概率与相似度概率的几何平均，权重λ=0.8）
Top-1 : accuracy=57.37%
Top-3 : accuracy=73.13%
Top-5 : accuracy=75.96%
Top-10 : accuracy=78.38%

[Score: fusion_arith_lambda80] （算术平均融合λ=0.8：频率概率与相似度概率的算术平均，权重λ=0.8）
Top-1 : accuracy=57.37%
Top-3 : accuracy=73.13%
Top-5 : accuracy=75.96%
Top-10 : accuracy=78.38%

[Score: fusion_geomean_lambda60] （几何平均融合λ=0.6：频率概率与相似度概率的几何平均，权重λ=0.6）
Top-1 : accuracy=57.37%
Top-3 : accuracy=73.13%
Top-5 : accuracy=75.96%
Top-10 : accuracy=78.38%

[Score: fusion_arith_lambda60] （算术平均融合λ=0.6：频率概率与相似度概率的算术平均，权重λ=0.6）
Top-1 : accuracy=57.37%
Top-3 : accuracy=72.93%
Top-5 : accuracy=75.96%
Top-10 : accuracy=78.38%

[Score: combo_freq_laststep_priority] （频率+最后步优先：若末步相似度≥0.85，则优先0.9×末步相似度+0.1×frequency_prob，否则保持frequency_prob）
Top-1   : accuracy=57.17%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.59%

[Score: combo_freq_tailmax_priority] （频率+末段最大值优先：若末段最大相似度≥0.85，则提升为0.85×末段最大+0.15×frequency_prob，否则保持频率）
Top-1   : accuracy=56.57%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%

[Score: combo_freq_laststep_entropy_switch] （频率+最后步熵切换：在频率熵高于0.4时，混合0.6×frequency_prob+0.4×末步相似度，否则使用频率）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_tailmax_superboost] （频率+末段最大值超级提升：frequency_prob+0.35×末段最大相似度，突出峰值质量）
Top-1   : accuracy=56.57%
Top-3   : accuracy=72.73%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%

[Score: combo_freq_laststep_entropy_penalty] （频率+最后步熵惩罚：frequency_prob×(1-0.5×entropy)+0.3×entropy×末步相似度）
Top-1   : accuracy=57.37%
Top-3   : accuracy=73.13%
Top-5   : accuracy=76.16%
Top-10  : accuracy=78.59%

[Score: combo_freq_laststep_diff_gate_strict] （频率+最后步严格差异门控：当末步相似度≥0.85且末步与均值差异≥0.65时，额外加0.3×末步相似度，否则保持频率）
Top-1   : accuracy=57.37%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.59%

[Score: combo_freq_tailmax_superboost] （频率+末段最大值提升：frequency_prob+0.35×末段最大相似度）
Top-1   : accuracy=56.77%
Top-3   : accuracy=72.73%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%

2025-09-23 Run 6 - Frequency/Last50 fusion (no smoothing)

[Score: fusion_freq_last50mean_arith] （频率+末50步均值融合：老师提出的方案，0.5×frequency_prob + 0.5×sim_last50_prob_tau0.1）
Top-1   : accuracy=57.37%
Top-3   : accuracy=72.93%
Top-5   : accuracy=75.96%
Top-10  : accuracy=78.38%
