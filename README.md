1. README.md
研究のフェーズ2（拡張学術的バリデーション）としての位置づけを明確にし、数理的な特徴を強調した構成にしています。

Markdown
# Infrastructure Maintenance Simulation - Phase 2: Extended Academic Validation

このリポジトリは、前田 (2020) のインフラ予防保全モデルに対し、統計学的・計算機科学的な観点から「拡張バリデーション」を行うためのシミュレーション・プラットフォームです。
主に、観測ノイズやデータ汚染が存在する過酷なデータ環境下での、ベイズ的同一集団捕捉アルゴリズムの堅牢性を検証します。

## 背景
初期検証（Phase 1）で示された理論モデルを実社会のインフラ管理システムに実装する際、大規模データにおける「リンドレーのパラドックス」や「次元の呪い」といった構造的課題が浮き彫りとなりました。本フェーズ（Phase 2）では、これらの課題を数理統計学的に解決する手法を提案・検証します。

## 主要な検証項目 (Phases H-M)
本スクリプト (`phase2_validation.py`) は、以下の高度な検証を自動実行します。

- **Phase H: K-scaling & Hierarchical Strategy**: パラメータ数 $K$ の増大に伴う偽陽性の抑制。
- **Phase I: Improved Bayes Factor**: $\sigma$（観測ノイズ）情報を組み込んだ動的判定境界。
- **Phase J: Heterogeneous Noise**: 評価者の熟練度による不均一なノイズへの耐性。
- **Phase K: Data Contamination**: 記録ミス等の外れ値（$\epsilon$-contamination）に対する正則化の効果。
- **Phase L: Decision Threshold Optimization**: 保全意思決定における損失関数に基づいた最適閾値の導出。
- **Phase M: Sample Size & Power**: 統計的検出力に基づく必要な点検サンプル数の推計。

## 数理的アプローチ
- **微小ステップモデル**: 連続的な物理劣化を再現するための離散近似の高度化。
- **正則化ベイズ**: ラグランジュ未定乗数法的制約を用いた、ノイズ過適合の防止。
- **情報的健康 (Informational Health)**: アラート疲労を最小化する動的閾値アルゴリズム。

## セットアップ
1. リポジトリをクローン:
   ```bash
   git clone [https://github.com/yourusername/infra-maintenance-phase2.git](https://github.com/yourusername/infra-maintenance-phase2.git)
   cd infra-maintenance-phase2
依存パッケージのインストール:

Bash
pip install -r requirements.txt
使用方法
以下のコマンドを実行すると、シミュレーションが開始され、phase2_validation_results/ ディレクトリに詳細なグラフとデータが出力されます。

Bash
python phase2_validation.py
出力結果
実行後、以下のディレクトリに結果が保存されます：

Z_phase2_dashboard.png: 全検証項目のサマリーダッシュボード

phaseH_k_scaling.csv 等: 各検証項目の数値データ

著者
Yasuko Kawahata, Ph.D. (Rikkyo University)

Reference: 前田 典昭 (2020). 遷移確率の影響度を考慮した予防保全検討について.
