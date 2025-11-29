# vLLMにおけるメモリ管理とPagedAttentionの実装メカニズム解析

本ドキュメントは、vLLMのメモリ管理機構および「PagedAttention」の核心的な実装詳細について、エンジニアリング視点から解析しまとめたものである。特に、`cudaMalloc`によるメモリ確保の挙動と、CUDAカーネル内部でのアドレス解決ロジックに焦点を当てる。

## 1. 結論：ソフトウェア定義ページングの実体

vLLMの論文やドキュメントで言及される「ページング」とは、OSやGPUドライバが提供する仮想メモリ機構（VMM）を指すものではない。これは、アプリケーション（CUDAカーネル）レベルで実装された「ソフトウェア定義のページング機構」 である。

検証において観測された `cudaMalloc` の挙動と、vLLMの設計思想の整合性は以下の通りである。

* **観測事実:** `nsys` プロファイル上では、起動時に巨大な `cudaMalloc` が観測され、その後は動的なメモリ確保が発生しない。
* **実装実態:** vLLMはGPUメモリの大部分（例: 90%）を単一、または少数の巨大な配列として事前に確保する。これを「物理メモリプール」と見立て、vLLM内のメモリマネージャが論理的な「ブロック」単位でスロット管理を行う。

### メモリ管理の概念図

```mermaid
flowchart TB
    subgraph GPU_VRAM [GPU VRAM実体]
        direction TB
        HugeAlloc["cudaMallocで確保された巨大なByte Array"]
        
        subgraph PhysicalBlocks [物理ブロックプール]
            PB0[Phys Block 0: 使用中]
            PB1[Phys Block 1: 空き]
            PB2[Phys Block 2: 使用中]
            PB3[Phys Block 3: 使用中]
            PB_N[...]
        end
    end

    subgraph LogicalSpace [論理リクエスト空間]
        ReqA["Request A (KV Cache)"]
        ReqB["Request B (KV Cache)"]
    end

    ReqA -- "論理Block 0" --> PB2
    ReqA -- "論理Block 1" --> PB0
    ReqB -- "論理Block 0" --> PB3

    HugeAlloc --- PhysicalBlocks
```

つまり、OSやドライバに対して「ページを割り当ててくれ」と都度要求するのではなく、**最初に借り切った広大な更地を、vLLM自身が区画整理して使用している**状態である。

---

## 2.  `cudaMalloc` の利用方法（メモリプールの正体）

vLLMがドライバAPIによるページングではなく、`cudaMalloc` によるプール管理を採用し、オーバーヘッドの排除と制御の確実性を達成している。

### 確保のメカニズム
1.  **初期化:** vLLM起動時、指定されたGPUメモリ使用率（デフォルト90%など）に基づき、`cudaMalloc` を実行する。
2.  **実体:** これは巨大な1次元配列（Tensor）として確保される。
3.  **ブロック化:** この配列を固定サイズ（例: 16トークン分）の「物理ブロック」に論理的に分割する。
4.  **管理:** Python/C++側のスケジューラが「どの物理ブロックが空いているか」を管理し、リクエストが来ると空きブロックIDを割り当てる。

この設計により、推論実行中（Runtime）における `cudaMalloc` / `cudaFree` の発行を完全に抑制し、同期オーバーヘッドやメモリ断片化を防いでいる。

---

## 3. 「自前実装」の正体：PagedAttentionカーネル

`cuBLAS` やオリジナルの `FlashAttention` は、メモリ領域が**物理的に（あるいは仮想アドレス空間上で）連続していること**を前提としている。しかし、vLLMのブロック管理では、一つのリクエストに対応するデータが巨大配列内のバラバラな位置（不連続な物理ブロック）に点在することになる。

これを解決するために実装されたのが、**PagedAttention** というカスタムCUDAカーネルである。

### 通常のAttention vs PagedAttention

| 特徴 | 通常のAttention / cuBLAS | vLLM (PagedAttention) |
| :--- | :--- | :--- |
| **メモリ配置** | 連続している必要がある (Contiguous) | **不連続で良い (Non-contiguous)** |
| **アクセス方法** | `BasePtr + Offset` で計算 | **Block Tableを参照してジャンプ** |
| **実装** | 標準ライブラリ利用可能 | **専用のCUDAカーネルを自作** |

### アクセス方式の比較

```mermaid
graph LR
    subgraph Standard [通常のAttention]
        BasePtr_S[Base Pointer] --> ContiguousData[連続したデータ領域]
        Access_S[Base + Index] -.-> ContiguousData
    end

    subgraph Paged [PagedAttention]
        BasePtr_P[Global Pool Pointer] --> ScatteredPool[巨大なメモリプール]
        BlockTable[Block Table]
        
        LogicIdx[論理Index] --> BlockTable
        BlockTable -- "物理Block ID" --> AddressCalc[アドレス計算]
        AddressCalc -- "Pool内のOffset" --> ScatteredPool
    end
```

`nsys` で観測すべきは `cudaMalloc` ではなく、実行されているカーネル名である。`vllm_paged_attention_kernel` といった名称のカーネルが、この不連続なメモリアクセスを一手に引き受けている。

---

## 4. カーネルコード解析：アドレス解決のロジック

vLLMのソースコード（`vllm-project/vllm`）において、核心となる記述は `csrc/attention/attention_kernels.cu` 付近に存在する。ここで、物理アドレスへの変換が行われている。

### カーネル引数：プールとテーブルの受け渡し

カーネルのエントリーポイントには、リクエストごとのポインタではなく、**全リクエスト共有の巨大プール**と**変換テーブル**が渡される。

```cpp
// csrc/attention/attention_kernels.cu (概念的抜粋)

template<typename scalar_t, int BLOCK_SIZE, ...>
__global__ void paged_attention_kernel(
    ...
    // 【重要】cudaMallocされた巨大なK用プールへのポインタ（物理メモリ相当）
    const scalar_t* __restrict__ k_cache,
    
    // 【重要】cudaMallocされた巨大なV用プールへのポインタ
    const scalar_t* __restrict__ v_cache,
    
    // 【重要】論理ブロックID → 物理ブロックID 変換テーブル
    // 形状: [num_seqs, max_num_blocks_per_seq]
    const int* __restrict__ block_tables,
    
    // 各リクエストのコンテキスト長
    const int* __restrict__ context_lens,
    
    // ストライド計算用の最大ブロック数
    const int max_num_blocks_per_seq,
    ...
)
```

### アドレス解決ロジック：魔法のインデックス計算

カーネル内部では、以下のような2段階のルックアップを行い、巨大プール内の正しい位置を特定する。

```cpp
// カーネル内部ロジック（概念コード）

// 1. 論理ブロックIDの算出
//    例: ブロックサイズ16, 現在35番目のトークン -> 論理ブロックIDは 2
const int logical_block_index = token_idx / BLOCK_SIZE;

// 2. ブロック内オフセットの算出
//    例: 35 % 16 = 3
const int block_offset = token_idx % BLOCK_SIZE;

// 3. 【核心】ブロックテーブル参照による物理ブロックIDの取得
//    "このシーケンス(batch_idx)の、この論理ブロック" に対応する物理IDを取得
const int physical_block_number = block_tables[
    batch_idx * max_num_blocks_per_seq + logical_block_index
];

// 4. 物理メモリアドレス（オフセット）の計算
//    物理ブロックの先頭アドレス + ブロック内オフセット
const int64_t physical_offset = 
    (int64_t)physical_block_number * (BLOCK_SIZE * num_heads * head_size) 
    + block_offset * (num_heads * head_size)
    + ...; // head等の微調整

// 5. 巨大プールからデータフェッチ
scalar_t k_val = k_cache[physical_offset];
```

### アドレス解決フローチャート

```mermaid
graph TD
    Start([トークン読み出し開始])
    Input[入力: Token Index, Batch Index]
    
    subgraph LogicalCalculation [論理計算]
        CalcL["論理Block ID = TokenIdx / BlockSize"]
        CalcO["Block内 Offset = TokenIdx % BlockSize"]
    end
    
    subgraph TableLookup [テーブル参照]
        TableAddr["Table Index = BatchIdx * Stride + LogicalBlockID"]
        FetchPhys["物理Block ID = block_tables[Table Index]"]
    end
    
    subgraph PhysicalCalculation [物理アドレス計算]
        BaseCalc["Block先頭 = 物理BlockID * BlockSize * HeadSize"]
        FinalAddr["最終アドレス = Block先頭 + Block内Offset"]
    end
    
    Access["Global Memory Access: k_cache[最終アドレス]"]
    
    Start --> Input --> LogicalCalculation
    CalcL --> TableAddr
    TableAddr --> FetchPhys
    FetchPhys --> BaseCalc
    CalcO --> FinalAddr
    BaseCalc --> FinalAddr
    FinalAddr --> Access
```

---

## 5. パフォーマンス最適化とVMM非採用の理由

### なぜドライバAPI（cuMemMap等）を使わないのか？

理論上は `cuMemMap` 等の Virtual Memory Management (VMM) API を使用すれば、バラバラな物理ページを連続した仮想アドレスにマッピングし、既存の `cuBLAS` を騙して使うことは可能である。しかし、vLLMは以下の理由からこれを採用していないと推測される。

1.  **TLBスラッシングのリスク:**
    ドライバレベルで数KB単位の細かいマッピングを大量に行うと、GPUのTLB（Translation Lookaside Buffer）のヒット率が著しく低下し、メモリアクセスレイテンシが増大する。
2.  **ポータビリティと複雑性:**
    VMM APIは低レイヤーであり、ハードウェア世代やドライババージョンへの依存度が高い。`cudaMalloc` + カスタムカーネルのアプローチは、標準的なCUDA機能のみで完結するため堅牢である。
3.  **Kernel Fusion（カーネル融合）の自由度:**
    PagedAttentionは単なるメモリ読み出しではなく、SoftmaxやDot Productといった計算と融合されている。専用カーネル内でアドレス解決を行うことで、レジスタ使用量の調整やパイプラインの隠蔽が可能となる。

### バラバラな配置でも高速な理由

不連続なメモリ配置は通常パフォーマンスを落とすが、vLLMは以下の手法で帯域幅を維持している。

* **ブロック単位のコアレスアクセス:**
    1スレッドが1トークンを読むのではなく、Warp（32スレッド）全体で協力して「1つの物理ブロック（例: 16トークン分）」をロードする。物理ブロック内部は連続しているため、GPUのメモリコントローラに対して効率的な**Coalesced Access**（コアレスアクセス）が機能する。
* **Shared Memory キャッシング:**
    読み出したブロックデータは、高速なL1/Shared Memoryに即座に乗せられ、重い行列計算はそこで行われる。

## 6. 総括

検証者の推察通り、vLLMはOSのページング機構を模倣したロジックを、**アプリケーション層（CUDAカーネル内部）で完全に再実装**している。

* メモリ確保は `cudaMalloc` による巨大プールの一括確保である。
* `cuBLAS` や `FlashAttention` ライブラリは使用せず（またはラップせず）、自前の `PagedAttention` カーネル内で論理-物理アドレス変換を行っている。
* これにより、断片化のないメモリ効率と、カーネル融合による計算効率の両立を実現している。