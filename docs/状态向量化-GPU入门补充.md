# 状态向量化：GPU 入门补充说明

本文配合你提供的“状态向量化”文档阅读，面向尚未接触 GPU 编程的读者。章节与原文对应，重点解释 GPU 背景、数据布局与小例子。

项目依据为当前 checked 路径的 `CheckedValueEncoder` 和 `GPUCheckedTla.cu`。标记为“教学示例”的代码用于说明原理，不是项目原样代码，也没有进行 CUDA 编译或 GPU 运行验证。原文粘贴后缺失的表格，以下根据当前源码补充。

## 阅读前：先认识六个词

| 名称 | 入门解释 | 在本项目中的作用 |
|---|---|---|
| CPU / host（主机） | 执行 Java、操作系统和原生 C++ 控制代码的处理器及其一侧环境 | 解析模型、编码状态、编译 Next、组织批次和处理结果 |
| GPU / device（设备） | 执行 CUDA 并行计算的处理器及其一侧环境 | 同时扩展多个源状态，执行编码值运算 |
| 显存 / device memory | GPU 计算使用的设备内存；在本项目的数据路径中需要显式分配和传输 | 保存输入、工作值堆、根表、visited 和输出等 |
| CUDA | NVIDIA GPU 的编程平台；本项目使用 CUDA C++ | 提供 GPU 函数、内存分配、数据传输和线程调度接口 |
| kernel（内核） | CPU 发起、由许多 GPU 线程执行的函数 | `genericResidentStepKernel` 负责状态扩展 |
| thread（线程） | 执行一份 kernel 函数体的工作单元，各线程通过编号区分任务 | 当前基础扩展内核中，一个有效线程处理一个源状态 |

先记住职责划分：Java 整理数据，原生 C++ 安排设备工作，GPU 读取约定好的数据并计算。

这里“状态向量化”主要指状态数据的数组化、结构化表示。它本身不会自动产生并行，也不表示调用某条 SIMD 向量指令；真正并行发生在后续 kernel 启动和线程执行阶段。

## 1. 补充到“为什么需要状态向量化”：GPU 为什么不能直接使用 Java 对象

### 1.1 Java 对象引用依赖 JVM

原文中的：

```text
values[2] → TupleValue → IntValue(1)、IntValue(2)
```

表示 Java 运行时能够沿对象引用访问元组及其元素。JVM 知道对象的布局、类信息以及方法，也负责内存管理。

CUDA C++ 设备代码不能把一个 Java 引用直接当作自己的值对象使用。把对象引用的数值传过去，并没有传递它指向的对象图，也没有让 GPU 获得 JVM 的对象解释能力或 Java 方法实现。

因此，本项目在 CPU 侧先做显式编码：

```text
CPU 上的 Java 值对象图
    ↓ CheckedValueEncoder：编码内容和引用关系
CPU 上的 int[] roots 与 long[] heap
    ↓ JNI / 原生 C++，然后安排设备传输
GPU 上的根表与编码值堆
    ↓ CUDA 按标签和下标计算
```

统一内存、统一虚拟寻址等 CUDA 功能也不会自动把 Java 对象转换成设备可执行的 Java 类；本项目采用的是显式编码和传输路径。

### 1.2 为什么采用连续数组

数组让程序能用“起点、元素数量、元素宽度”描述一段数据，因此便于批量分配、传输和索引。

当前 GPU 工作区的实际分配见 [GPUCheckedTla.cu:5887](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:5887)：

```cpp
cudaMalloc(&gGenericHeap,
           (size_t) gGenericHeapWords * sizeof(long long));
```

这句让 CUDA 为工作值堆分配设备内存。它不编码 Java 对象，也不自动填入状态内容。

输入上传的实际调用见 [GPUCheckedTla.cu:7610](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7610)：

```cpp
cudaMemcpyAsync(gGpuInputHeap[slot],
                gGpuPinnedInputHeap[slot],
                (size_t) dynamicWords * sizeof(long long),
                cudaMemcpyHostToDevice, gGpuUploadStream);
```

按参数顺序读，就是“把源缓冲中的若干字节，按主机到设备的方向，安排到指定 CUDA 流中复制到目标缓冲”。`Async` 表示异步安排操作；真正使用数据前仍需满足完成顺序。

本项目实际先用 `memcpy` 将普通主机数据复制到 pinned（页锁定）主机缓冲，再执行上述上传。pinned 缓冲仍在主机侧，供异步传输使用。

### 1.3 CPU 数组和 GPU 数组是不同的存储位置

`hostHeap` 和 `deviceHeap` 即使内容一致，也通常位于不同位置。复制数据后，对应下标仍可表示同一个编码对象，但两侧的数组基地址不同。

所以项目在引用中保存数组下标，而不是把 Java 地址写入数据。

## 2. 补充到“一个状态由哪些数据组成”：值、引用、下标和字节

### 2.1 补全字段表

数据结构见 [CheckedValueEncoder.java:678](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:678)。

| 字段 | 类型 | 内容 |
|---|---|---|
| `variableNames` | `String[]` | 各变量槽位对应的名称 |
| `variableNameIds` | `long[]` | 变量名称的稳定标识 |
| `roots` | `int[]` | 各变量的值对象在语义值堆中的起始下标 |
| `heap` | `long[]` | 编码对象头、载荷及子对象引用 |

根表和值堆是 GPU 执行需要的核心数据；Java 的变量名字符串并不因此成为 GPU 可以直接使用的 Java 对象。

### 2.2 一个根引用不是变量值本身

如果：

```text
roots[0] = 5
```

它表示“第 0 个变量的值对象从 `heap[5]` 开始”。变量值需要根据 `heap[5]` 的类型和编码继续解析，不能直接认定变量等于整数 5。

根下标也不是状态编号：状态编号用来选择根表中的一行，根下标用来选择值堆中的对象。

这里下标从 0 开始，`roots[i] = 0` 可以合法地引用 `heap[0]`，不要把它误认为空指针。

### 2.3 bit、byte、word 分别是什么

| 单位或类型 | 本文中的含义 |
|---|---|
| bit（位） | 一个 0 或 1 |
| byte（字节） | 8 bit |
| 根表的一个 `int` | 32 bit，即 4 byte |
| 值堆的一个 `long` / `long long` | 64 bit，即 8 byte |
| 一个 heap word（堆字） | 本项目中指一个 64 位值堆元素，即 8 byte |

“word”的大小取决于上下文；这里按项目的 64 位值堆定义理解。

假设根下标为 5，则对象头位于数组起点之后的 `5 × 8 = 40` 字节处。在 C++ 中：

```cpp
heap[5]       // 取第 5 个 64 位元素
*(heap + 5)   // 同一含义；编译器自动按元素宽度换算地址
```

因此 `heap + 5` 已经偏移了 40 字节，不能再把下标乘以 8 后传给数组索引。

### 2.4 状态“固定长度”的是哪一部分

模型有 `m` 个变量时，每个状态有 `m` 个根槽位。变量是整数还是大型集合，都只用一个根槽位作为入口。

但根指向的对象大小不同，所以整个状态的编码占用并不固定。固定长度的是变量根向量，值对象大小由 heap 承担。

## 3. 补充到“变量顺序如何保证一致”：槽位是双方的数据约定

GPU 指令里的变量通常是编号，不是字符串名称。若约定：

```text
槽位 0 → x
槽位 1 → ready
槽位 2 → q
```

则 `LOAD_VAR 0` 的含义是“从根向量第 0 项取得 x 的值引用”。

编码器按 `state.getVars()` 的顺序填根表，见 [CheckedValueEncoder.java:77](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:77)。Next 编译器也必须采用相同布局。

这类似调用函数时参数顺序必须一致：第一个参数不能由调用方当作 x，却被接收方当作 q。GPU 不会通过数值内容自动发现槽位错位。

这种约定属于数据 ABI，即数据生产者和消费者共同遵守的二进制布局规则，包括变量顺序、元素宽度、类型标签和引用单位。

## 4. 补充到“heap 中的值如何编码”：GPU 怎么识别类型

### 4.1 为什么数组元素都是 64 位，却能表示不同类型

设备读到一个 64 位整数时，硬件不会自动知道它代表 TLA+ 整数、布尔值还是元组。项目通过对象头中的 `tag` 规定解释方式。

头部字段为：

| 位范围 | 字段 | 用途 |
|---|---|---|
| 63～56 | `tag`，8 位 | 对象类型 |
| 55～32 | `arity`，24 位 | 元素或字段数量 |
| 31～0 | `aux`，32 位 | 立即值或辅助信息 |

GPU 的解码函数见 [GPUCheckedTla.cu:415](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:415)。源码中的 `__device__` 表示设备端函数；`__host__ __device__` 表示该函数可分别编译用于 CPU 与 GPU，并非两个处理器自动同时执行。

### 4.2 位移和掩码怎么读

以整数 3 为例，当前 `TAG_INT = 2`：

```text
tag = 2，arity = 0，aux = 3
对象头 = 0x0200000000000003
```

其中 `0x` 表示十六进制，每个十六进制数字代表 4 bit。

构造头部时：

```java
((long) tag << 56)       // 把类型编号放入最高的 8 位
((long) arity << 32)     // 把元素数量放入中间的 24 位
aux & 0xffffffffL        // 仅保留 aux 最低的 32 位
```

`<<` 是左移，`&` 是按位与，`|` 是按位或。三个字段占用互不重叠的位置，因此可以用按位或合成一个头部。实际代码还会对 `tag` 和 `arity` 做掩码。

提取类型时，把头部按无符号数右移 56 位，再用 `0xff` 仅保留 8 位；提取 `aux` 时用 `0xffffffff` 保留低 32 位。负整数也使用这 32 位编码，但读取时必须按有符号 32 位值解释，不能把所有 `aux` 都当作正整数。

### 4.3 补全常用对象布局表

`H` 表示一个 64 位头部，`ref` 表示子对象在 heap 中的下标。以下大小只计算对象本身，不包含被引用的子对象。

| 类型 | 对象自身的布局 | 自身占用 word 数 |
|---|---|---:|
| 整数 | `H(INT, 0, 整数的低32位)` | 1 |
| 布尔值 | `H(BOOL, 0, 0或1)` | 1 |
| 元组 | `H(TUPLE, n, 0), ref₀, …, refₙ₋₁` | `1+n` |
| 显式有限集合 | `H(SET_ENUM, n, 0), ref₀, …, refₙ₋₁` | `1+n` |
| 整数区间 | `H(INTERVAL, 0, 0), 下界, 上界` | 3 |
| 记录 | `H(RECORD, n, 0), n个字段名ID, n个值引用` | `1+2n` |
| 显式定义域函数 | `H(FCN_RCD, n, EXPLICIT), n个定义域引用, n个值引用` | `1+2n` |
| 区间定义域函数 | `H(FCN_RCD, n, INTERVAL), 下界, 上界, n个值引用` | `3+n` |

布局依据见 [CheckedValueEncoder.java:354](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:354)。

元组和集合的物理布局相似，但类型标签决定运算语义。元组比较要考虑元素位置；集合相等需要按集合语义判断。把内容变成数组之后，CUDA 仍然需要实现这些 TLA+ 运算。

## 5. 补充到“完整编码”：沿下标亲手读一次数据

仍使用原文状态：

```tla
/\ x = 3
/\ ready = TRUE
/\ q = <<1, 2>>
```

假设变量顺序为 `[x, ready, q]`，单状态编码结果为：

```text
roots = [0, 1, 2]
```

| heap 下标 | 内容 | 对应的 64 位十六进制字 |
|---:|---|---|
| 0 | `H(INT, 0, 3)` | `0x0200000000000003` |
| 1 | `H(BOOL, 0, 1)` | `0x0100000000000001` |
| 2 | `H(TUPLE, 2, 0)` | `0x0400000200000000` |
| 3 | 第一个元素引用：5 | `0x0000000000000005` |
| 4 | 第二个元素引用：6 | `0x0000000000000006` |
| 5 | `H(INT, 0, 1)` | `0x0200000000000001` |
| 6 | `H(INT, 0, 2)` | `0x0200000000000002` |

其中 `heap[3]` 和 `heap[4]` 是元组的引用载荷，不是两个新的对象头。解析时必须先读类型，再按该类型的布局区分头部、内容和引用。

### 5.1 GPU 读取 x

教学示例：

```cpp
int offset = roots[0];                         // 得到 0
unsigned long long h = (unsigned long long) heap[offset];
int tag = (int) ((h >> 56) & 0xffULL);         // 得到 INT 的标签 2
unsigned int bits = (unsigned int) (h & 0xffffffffULL);
// 本例 bits = 3；完整整数解码还要按有符号32位规则解释。
```

读取过程是“根表 → 对象头 → 根据类型解析内容”。读取已有整数不需要在工作堆中新建一个整数对象。

### 5.2 GPU 读取 q 的第二个元素

```text
roots[2] = 2
    → heap[2] 确认是长度为 2 的元组
    → heap[2 + 1 + 1]，即 heap[4]，取得引用 6
    → heap[6] 解析出整数 2
```

这里 TLA+ 的元组下标从 1 开始，C++ 数组下标从 0 开始。对象头后面的第 0 项引用对应 TLA+ 第 1 个元素，第 1 项引用对应第 2 个元素。

GPU 也必须逐级取得这些引用；“连续 heap”不代表嵌套值的访问完全没有间接读取。

### 5.3 68 byte 怎么算

```text
3 个根 × 4 byte + 7 个值堆字 × 8 byte = 68 byte
```

这是这个独立编码状态的数组元素载荷，不含 Java 数组头、元数据、缓冲容量余量和设备上的其他辅助结构。放入共享堆后，也不能简单把每个状态的独立编码大小相加，就认为一定等于实际占用。

## 6. 补充到“对象共享与后继更新”：为什么可以只换根

### 6.1 共享的是已有对象的位置

如果两个根都为 20，它们引用同一工作堆中的同一个对象。这能避免重复存储和复制该对象。

原始 Java 编码器中的 `seen` 主要记录同一个编码过程内已经处理的复合对象身份，见 [CheckedValueEncoder.java:693](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:693)。它不是跨所有状态、所有 Segment 自动合并内容相等对象的全局表。每次独立调用 `encodeSemanticState()` 都会创建编码器。

### 6.2 候选更新先改根，已有对象保持可共享

对于原文的状态，若 Next 要求 x 增加、其他变量不变，可以构造：

```text
源状态根 = [0, 1, 2]
后继根   = [7, 1, 2]
```

`heap[7]` 保存新整数 4，其他两个根继续引用已有对象。

在这个共享生命周期中，已有值对象应保持不可变。如果直接把 `heap[0]` 中的整数 3 改成 4，仍指向它的源状态也会被改变。正确的构造方式是写入新对象，再让后继根引用新对象。

这相当于“复制少量入口，复用大部分内容”。对嵌套容器更新，通常要建立更新后的容器结构，并复用其中未变化的子对象。

### 6.3 新值写在哪里：追加分配与原子操作

工作堆已经用 `cudaMalloc` 分配成一大块内存。创建新对象时，项目从这块内存中领取一段空间，实际代码见 [GPUCheckedTla.cu:1084](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1084)：

```cpp
const int off = atomicAdd(heapTop, words);
if (off < 0 || off + words > heapWords) return false;
```

| 名称 | 含义 |
|---|---|
| `heapTop` | 指向共享分配游标的指针 |
| `*heapTop` | 下一段空闲空间的起始下标 |
| `words` | 本次需要多少个 64 位字 |
| `off` | 原子加返回的旧游标，即本次领取空间的起点 |

假设原游标为 7，一次申请 1 个字，则该申请得到 `off = 7`，游标变成 8。

多个线程可能同时申请。原子加让“领取旧位置并推进游标”不可分割，避免两次成功申请领取重叠空间。它不负责初始化对象内容，也不表示任意其他线程已经可以安全读取新对象；读取还需要正确的执行顺序。

整数的实际写入见 [GPUCheckedTla.cu:1092](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:1092)：先申请 1 个字，再写入整数头部并返回值引用。

这里还要区分“已分配容量”和“当前已用长度”。`heapWords` 是总容量，`heapTop` 是使用进度，`off` 是本次对象位置；`atomicAdd` 不会扩大显存容量。容量检查失败时，上面的代码也不会自动回退已经增加的游标。

## 7. 补充到“多个状态与偏移搬迁”：GPU 线程怎样使用根表

### 7.1 多个状态展开成一维数组

设每个状态有 3 个变量，根表可以理解为：

```text
roots = [S0.x, S0.ready, S0.q, S1.x, S1.ready, S1.q, ...]
```

这里 `S0.x` 等记号表示相应变量的根引用。第 s 个状态、第 v 个变量的根在：

```cpp
roots[s * 3 + v]
```

先跨过前 s 个状态占用的根，再选择当前状态的第 v 个槽位。源码实际访问见 [GPUCheckedTla.cu:4648](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:4648)。

### 7.2 一个 kernel 中为什么可以同时处理多个状态

CPU 只启动一次 kernel，GPU 会让许多线程执行同一个函数。各线程根据编号选择自己的输入。

项目计算线程编号的代码见 [GPUCheckedTla.cu:4616](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:4616)：

```cpp
const int idx = blockIdx.x * blockDim.x + threadIdx.x;
if (idx >= currentSize) return;
const int stateIndex = current[idx];
```

| 名称 | 入门解释 |
|---|---|
| `blockIdx.x` | 当前线程块的编号 |
| `blockDim.x` | 每个块包含的线程数 |
| `threadIdx.x` | 当前线程在块内的编号 |
| `idx` | 当前批次中从 0 开始的线程总编号 |
| `current[idx]` | 该线程本次负责的源状态编号 |

假设每块 128 个线程，第 2 个块（编号 1）的第 3 个线程（编号 2）的总编号为 `1 × 128 + 2 = 130`。

当前基础 Next 内核让一个有效线程扩展一个源状态。这个线程仍会在内部枚举多个后继，并非一个线程只生成一个后继。

### 7.3 一个最小的读取教学示例

以下 kernel 只展示如何让不同线程读取不同状态的根；它没有实现项目的完整 Next 求值，也没有读取根所指向的值对象：

```cpp
__global__ void readVariableRoots(
        const int* roots, int stateCount, int varCount,
        int variableSlot, int* outputOffsets) {
    int s = blockIdx.x * blockDim.x + threadIdx.x;
    if (s >= stateCount) return;
    outputOffsets[s] = roots[s * varCount + variableSlot];
}

// CPU 侧启动片段；假定设备缓冲已分配、输入已上传且参数合法：
int threads = 128;
if (stateCount > 0) {
    int blocks = (stateCount + threads - 1) / threads;
    readVariableRoots<<<blocks, threads>>>(
        deviceRoots, stateCount, varCount, variableSlot, deviceOutputOffsets);
}
```

`<<<blocks, threads>>>` 指定线程块数量和每块线程数。向上取整可能产生多余线程，所以要检查 `s >= stateCount`。启动调用通常不会等待设备执行完毕；读取结果或复用相关缓冲前需要等待正确的完成条件。

本项目还使用 `current` 索引表和多个设备缓冲，不能用这个教学 kernel 替代项目的扩展内核。

### 7.4 连续存放为什么有帮助，又为什么不保证快

GPU 通常按 warp（一组 32 个线程）执行线程指令。若邻近线程访问邻近地址，硬件通常能更高效地合并内存访问，称为合并访存。

但当前根表按状态排列，同一条指令中相邻线程读取同一个变量时，位置相差 `varCount` 个根槽位；读取嵌套对象还要沿引用跳转。因此不能简单认定“连续 heap 就保证全部访问合并”。

不同线程负责的状态也可能具有不同分支数和枚举次数。同一个 warp 内执行不同路径时可能发生分支分歧，某些线程需要等待其他路径执行。这是状态布局之外的另一个性能因素。

### 7.5 CPU 到 GPU 复制与合并值堆，是两种不同的搬迁

如果只是把一个 heap 原样复制到 GPU，并保持各对象的数组下标，根下标通常无需改变。变化的是数组基地址。

如果把一个 heap 追加到另一个 heap 的下标 100 处，对象下标发生变化，才需要重定位：

```text
原根 [0, 1, 2] → 新根 [100, 101, 102]
元组的子引用 [5, 6] → [105, 106]
```

头部里保存的整数 3、区间上下界、字段名 ID 都不是堆引用，不能跟着加 100。

因此，重定位要按类型解析，仅修改真正的引用字段。实际实现见 [CheckedValueEncoder.java:379](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/CheckedValueEncoder.java:379)。初始批次将独立状态放入分段布局时，见 [GpuTlaCheckedFrontier.java:1228](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GpuTlaCheckedFrontier.java:1228)。

实际 `gpu-segmented` 根表使用相对于“固定前缀 + 当前段动态堆”的下标。主机 Batch 还可以拼接多个独立 Segment；描述符负责定位每段的数据切片，根值不因此自动成为整个主机拼接数组的全局下标。

## 8. 补充到“压缩、语义相等和指纹”：对象位置不等于状态身份

### 8.1 输出压缩是重新布置对象

生成候选期间，工作堆可能积累临时值、被过滤候选的对象，以及 accepted 状态仍然需要的对象。

输出压缩从 accepted 根出发寻找可达动态对象，把需要保留的对象紧凑复制到输出区，然后修改对象内部引用和根表引用。

这个“压缩”指去掉不需要的对象并紧凑排列，不是 ZIP 那样的字节压缩。当前输出流程建立输出副本，不在每个输出 Chunk 后回收原工作堆。

由于中间空隙被去掉，旧下标到新下标通常不是统一加一个常量，需要建立映射表。同一输出 Chunk 内多个根引用同一个动态对象时，映射可以让它们继续共享该对象。

固定前缀引用保持原下标；动态对象的映射结果按“固定前缀之后的新布局”解释。实际输出调用链见 [GPUCheckedTla.cu:7908](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:7908)。

因此，一个根必须连同对应的 heap 布局和生命周期一起理解。脱离这些上下文单独保存一个偏移，不能确定它代表什么值。

### 8.2 补全编码、相等和指纹的职责表

| 概念 | 解决的问题 | 不能替代什么 |
|---|---|---|
| 状态编码 | 把完整语义结构表示成可访问的数据 | 不能仅凭布局相同或不同判定全部语义关系 |
| 语义相等 | 判断两个值或状态在 TLA+ 意义下是否相同 | 不能简单用堆下标相等替代 |
| 状态指纹 | 从状态内容计算有限位宽标识，支持 visited 查找 | 不能代替完整值结构参与任意 Next 求值，也不能消除碰撞可能 |

相同的整数可以位于不同的堆下标，语义相等的集合也可以采用不同元素排列。因此，对状态求指纹时需要读取根所指向的值内容，而不是只哈希根的整数。

状态指纹实现见 [GPUCheckedTla.cu:2857](/root/tlaplus-gpu/tlatools/org.lamport.tlatools/src/tlc2/tool/gpu/GPUCheckedTla.cu:2857)，它逐变量取得值引用并计算内容指纹。

### 8.3 固定格式仍然有容量边界

根表的 32 位引用、设备分配容量和结构遍历深度都有范围限制。用数组表示状态不意味着可以无限增长；原子分配也只在已有容量内领取空间。

另外，字符串、记录字段等依赖运行时注册元数据。单独拷贝 roots 和 heap 并不自动得到一个可以跨进程独立恢复全部 TLC 值的文件格式。

## 阅读原文时的对照清单

| 原文出现的词 | 阅读时应想到什么 |
|---|---|
| “状态向量化” | 用固定变量根入口和编码值堆组织状态 |
| “根” | 一个值对象在对应值堆中的起始下标 |
| “值堆” | 项目自定义的编码对象数组；不同于 JVM 的对象堆 |
| “64 位 word” | 一个 8 字节的值堆元素 |
| “类型标签” | 规定怎样解释头部、载荷和运算 |
| “线程读取状态” | 先选状态行，再选变量根，再访问值对象 |
| “共享” | 多个入口引用同一个已有对象，要求共享期间保持不可变 |
| “重定位” | 布局位置变化后，改写真正的引用字段 |
| “输出压缩” | 从保留根收集对象、紧凑排列并重映射引用 |
| “状态指纹” | 内容导出的有限位宽标识，服务于查重 |

对当前文档而言，最重要的阅读顺序是：先弄懂 roots 指向 heap，再弄懂标签怎样解释值，最后理解不同 GPU 线程怎样通过这些数组访问和构造不同状态。
