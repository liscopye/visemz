#include <torch/script.h>
#include <c10/cuda/CUDAStream.h>

#include <memory>
#include <unistd.h>
#include <math.h>
#include <chrono>
#include <omp.h>

#include "gpulz.cuh"

__global__ void convertUint8ToNormalizedFloat(const uint8_t *input, float *output, int numElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements)
    {
        output[idx] = input[idx] / 255.0f;
    }
}

__global__ void quantize(const float *input, int8_t *output, int numElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements)
    {
        output[idx] = int8_t(input[idx]);
    }
}

__global__ void dequantize(const int8_t *input, float *output, int numElements)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;

    if (idx < numElements)
    {
        output[idx] = float(input[idx]);
    }
}

void compress(const std::string &modelPath, const std::string &inputPath, const std::string &outputPath)
{
    std::cout << "Compressing..." << std::endl;
    std::cout << "Input: " << inputPath << std::endl;
    std::cout << "Model: " << modelPath << std::endl;
    std::cout << "Output: " << outputPath << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    int gpuIdx = 0;
    cudaSetDevice(gpuIdx);

    at::cuda::CUDAStream myStream = at::cuda::getStreamFromPool(false, gpuIdx);
    at::cuda::setCurrentCUDAStream(myStream);

    cudaStream_t stream = myStream.stream();

    const std::string deviceString = "cuda:" + std::to_string(gpuIdx);

    auto modelLoadStart = std::chrono::high_resolution_clock::now();
    torch::jit::script::Module module;
    try
    {
        // Deserialize the ScriptModule from a file using torch::jit::load().
        module = torch::jit::load(modelPath, deviceString);
        // module.to(torch::kHalf);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "error loading the model\n";
        return;
    }
    cudaStreamSynchronize(stream);
    auto modelLoadEnd = std::chrono::high_resolution_clock::now();

    size_t binaryFileSize = io::FileSize(inputPath);
    uint8_t *hInputArr;
    cudaMallocHost(&hInputArr, binaryFileSize);

    auto readStart = std::chrono::high_resolution_clock::now();
    io::read_binary_to_array<uint8_t>(inputPath, hInputArr, binaryFileSize);
    auto readEnd = std::chrono::high_resolution_clock::now();

    uint8_t *dInputArr;
    cudaMallocAsync(&dInputArr, binaryFileSize, stream);
    cudaMemcpyAsync(dInputArr, hInputArr, binaryFileSize, cudaMemcpyHostToDevice, stream);

    float *dInputArrFloat;
    cudaMallocAsync(&dInputArrFloat, binaryFileSize * sizeof(float), stream);

    int threadsPerBlock = 256;
    int blocksPerGrid = (binaryFileSize + threadsPerBlock - 1) / threadsPerBlock;

    convertUint8ToNormalizedFloat<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dInputArr, dInputArrFloat, binaryFileSize);

    cudaStreamSynchronize(stream);

    cudaFreeAsync(dInputArr, stream);

    uint32_t x = 2000;
    uint32_t y = 2000;

    auto dims = torch::IntArrayRef{1, 3, x, y};
    auto inputTensor = torch::from_blob(dInputArrFloat, dims, deviceString);
    // inputTensor.to(torch::kHalf);

    // Create a vector of inputs.
    std::vector<torch::jit::IValue> inferenceInputVec;
    inferenceInputVec.push_back(inputTensor);

    auto inferenceStart = std::chrono::high_resolution_clock::now();
    // Execute the model and turn its output into a tensor.
    at::Tensor outputTensor = module.forward(inferenceInputVec).toTensor();
    cudaStreamSynchronize(stream);
    auto inferenceEnd = std::chrono::high_resolution_clock::now();

    auto dInferenceOutput = outputTensor.data_ptr<float>();
    auto dInferenceOutputSize = outputTensor.sizes();
    size_t dInferenceOutputSizeTotal = dInferenceOutputSize[0] * dInferenceOutputSize[1] * dInferenceOutputSize[2] * dInferenceOutputSize[3];

    int8_t *dQuantizedOutput;
    cudaMallocAsync(&dQuantizedOutput, dInferenceOutputSizeTotal * sizeof(uint8_t), stream);

    // Kernel launch parameters
    threadsPerBlock = 256;
    blocksPerGrid = (dInferenceOutputSizeTotal + threadsPerBlock - 1) / threadsPerBlock;

    quantize<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dInferenceOutput, dQuantizedOutput, dInferenceOutputSizeTotal);

    uint32_t *dToWriteBack;
    cudaMallocAsync(&dToWriteBack, sizeof(uint8_t) * (dInferenceOutputSizeTotal / 4 + 1) * 4, stream);

    cudaMemcpyAsync(dToWriteBack, &x, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dToWriteBack + 1, &y, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

    cudaMemcpyAsync(dToWriteBack + 2, &dInferenceOutputSize[1], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dToWriteBack + 3, &dInferenceOutputSize[2], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
    cudaMemcpyAsync(dToWriteBack + 4, &dInferenceOutputSize[3], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

    uint32_t gpulzCompedSize = 0;

    auto gpulzStart = std::chrono::high_resolution_clock::now();
    gpulz::sparseGpulzComp(dQuantizedOutput, dToWriteBack, &gpulzCompedSize, dInferenceOutputSizeTotal, gpuIdx, stream);
    cudaStreamSynchronize(stream);
    auto gpulzEnd = std::chrono::high_resolution_clock::now();

    // uint32_t *hOutput;
    // cudaMallocHost(&hOutput, dInferenceOutputSizeTotal * sizeof(float) + sizeof(uint32_t) * 5);

    // hOutput[0] = x;
    // hOutput[1] = y;

    // hOutput[2] = dInferenceOutputSize[1];
    // hOutput[3] = dInferenceOutputSize[2];
    // hOutput[4] = dInferenceOutputSize[3];

    // cudaMemcpyAsync(hOutput + 5, dQuantizedOutput, dInferenceOutputSizeTotal * sizeof(float), cudaMemcpyDeviceToHost, stream);

    // cudaStreamSynchronize(stream);

    uint8_t *hOutput;
    cudaMallocHost(&hOutput, gpulzCompedSize + 5 * sizeof(uint32_t));
    cudaMemcpyAsync(hOutput, dToWriteBack, gpulzCompedSize + 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);

    auto writeStart = std::chrono::high_resolution_clock::now();
    io::write_array_to_binary<uint8_t>(outputPath, hOutput, gpulzCompedSize + 5 * sizeof(uint32_t));
    auto writeEnd = std::chrono::high_resolution_clock::now();

    cudaFreeHost(hInputArr);

    cudaFree(dInputArrFloat);
    cudaFree(dQuantizedOutput);
    cudaFree(dToWriteBack);

    auto end = std::chrono::high_resolution_clock::now();

    float compressionRatio = (float)binaryFileSize / ((float)gpulzCompedSize + 5.0f * sizeof(uint32_t));
    std::cout << "Compression ratio: " << compressionRatio << std::endl;

    // Calculate elapsed time in milliseconds
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    // Output the time elapsed
    std::cout << "Time taken for operation: " << duration.count() << " milliseconds." << std::endl;

    // Calculate elapsed time in milliseconds
    auto readDuration = std::chrono::duration_cast<std::chrono::milliseconds>(readEnd - readStart);
    
    // Output the time elapsed
    std::cout << "Time taken for readDuration: " << readDuration.count() << " milliseconds." << std::endl;

    // Calculate elapsed time in milliseconds
    auto modelLoadDuration = std::chrono::duration_cast<std::chrono::milliseconds>(modelLoadEnd - modelLoadStart);
    
    // Output the time elapsed
    std::cout << "Time taken for modelLoadDuration: " << modelLoadDuration.count() << " milliseconds." << std::endl;

    // Calculate elapsed time in milliseconds
    auto inferenceDuration = std::chrono::duration_cast<std::chrono::milliseconds>(inferenceEnd - inferenceStart);
    
    // Output the time elapsed
    std::cout << "Time taken for inferenceDuration: " << inferenceDuration.count() << " milliseconds." << std::endl;

    // Calculate elapsed time in milliseconds
    auto gpulzDuration = std::chrono::duration_cast<std::chrono::milliseconds>(gpulzEnd - gpulzStart);
    
    // Output the time elapsed
    std::cout << "Time taken for gpulzDuration: " << gpulzDuration.count() << " milliseconds." << std::endl;

    // Calculate elapsed time in milliseconds
    auto writeDuration = std::chrono::duration_cast<std::chrono::milliseconds>(writeEnd - writeStart);
    
    // Output the time elapsed
    std::cout << "Time taken for writeDuration: " << writeDuration.count() << " milliseconds." << std::endl;

    return;
}

void decompress(const std::string &modelPath, const std::string &inputPath, const std::string &outputPath)
{
    std::cout << "Decompressing..." << std::endl;
    std::cout << "Input: " << inputPath << std::endl;
    std::cout << "Model: " << modelPath << std::endl;
    std::cout << "Output: " << outputPath << std::endl;

    auto start = std::chrono::high_resolution_clock::now();

    int gpuIdx = 0;
    cudaSetDevice(gpuIdx);

    at::cuda::CUDAStream myStream = at::cuda::getStreamFromPool(false, gpuIdx);
    at::cuda::setCurrentCUDAStream(myStream);

    cudaStream_t stream = myStream.stream();

    const std::string deviceString = "cuda:" + std::to_string(gpuIdx);

    uint32_t x = 0;
    uint32_t y = 0;

    uint32_t dInferenceOutputSize0 = 0;
    uint32_t dInferenceOutputSize1 = 0;
    uint32_t dInferenceOutputSize2 = 0;

    uint32_t *hInputArr;
    size_t binaryFileSize = io::FileSize(inputPath);
    cudaMallocHost(&hInputArr, binaryFileSize);
    io::read_binary_to_array<uint32_t>(inputPath, hInputArr, binaryFileSize / sizeof(uint32_t));

    x = hInputArr[0];
    y = hInputArr[1];

    dInferenceOutputSize0 = hInputArr[2];
    dInferenceOutputSize1 = hInputArr[3];
    dInferenceOutputSize2 = hInputArr[4];

    uint8_t *dCompressedOutput;
    cudaMallocAsync(&dCompressedOutput, binaryFileSize - sizeof(uint32_t) * 5, stream);
    cudaMemcpyAsync(dCompressedOutput, hInputArr + 5, binaryFileSize - sizeof(uint32_t) * 5, cudaMemcpyHostToDevice, stream);

    INPUT_TYPE *dDecompedOutput;
    cudaMallocAsync(&dDecompedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 * sizeof(INPUT_TYPE), stream);

    gpulz::decompress(dCompressedOutput, dDecompedOutput, gpuIdx, stream);

    float *dDequantizedOutput;
    cudaMallocAsync(&dDequantizedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 * sizeof(float), stream);

    // Kernel launch parameters
    int threadsPerBlock = 256;
    int blocksPerGrid = (dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 + threadsPerBlock - 1) / threadsPerBlock;

    dequantize<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dDecompedOutput, dDequantizedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2);

    cudaStreamSynchronize(stream);

    auto dims = torch::IntArrayRef{1, dInferenceOutputSize0, dInferenceOutputSize1, dInferenceOutputSize2};
    auto inputTensor = torch::from_blob(dDequantizedOutput, dims, deviceString);

    torch::jit::script::Module synthesisModel;
    try
    {
        // Deserialize the ScriptModule from a file using torch::jit::load().
        synthesisModel = torch::jit::load(modelPath, deviceString);
    }
    catch (const c10::Error &e)
    {
        std::cerr << "error loading the model\n";
        return;
    }

    // Create a vector of inputs.
    std::vector<torch::jit::IValue> synthesisModelInputs;
    synthesisModelInputs.push_back(inputTensor);

    // Execute the model and turn its output into a tensor.
    at::Tensor tmp_output = synthesisModel.forward(synthesisModelInputs).toTensor();
    auto tmp_output_size = tmp_output.sizes();

    auto dSynthesisOutput = tmp_output.data_ptr<float>();

    float *hOutput;
    cudaMallocHost(&hOutput, 3 * x * y * sizeof(float));
    cudaMemcpyAsync(hOutput, dSynthesisOutput, 3 * x * y * sizeof(float), cudaMemcpyDeviceToHost, stream);

    cudaStreamSynchronize(stream);

    io::write_array_to_binary<float>(outputPath, hOutput, 3 * x * y);

    cudaFreeHost(hInputArr);
    cudaFreeHost(hOutput);

    cudaFree(dCompressedOutput);
    cudaFree(dDecompedOutput);
    cudaFree(dDequantizedOutput);

    auto end = std::chrono::high_resolution_clock::now();

    // Calculate elapsed time in milliseconds
    auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
    // Output the time elapsed
    std::cout << "Time taken for operation: " << duration.count() << " milliseconds." << std::endl;

    return;
}

// void ompCompress(const std::string &modelPath, const std::string &inputPath, const std::string &outputPath)
// {
//     std::cout << "Compressing..." << std::endl;
//     std::cout << "Input: " << inputPath << std::endl;
//     std::cout << "Model: " << modelPath << std::endl;
//     std::cout << "Output: " << outputPath << std::endl;

//     auto start = std::chrono::high_resolution_clock::now();

//     int gpuIdx = 0;
//     cudaSetDevice(gpuIdx);

//     at::cuda::CUDAStream myStream[4];
//     for (int i = 0; i < 4; i++)
//     {
//         myStream[i] = at::cuda::getStreamFromPool(false, gpuIdx);
//     }

//     at::cuda::setCurrentCUDAStream(myStream[0]);

//     cudaStream_t stream = myStream[0].stream();

//     const std::string deviceString = "cuda:" + std::to_string(gpuIdx);

//     torch::jit::script::Module module;
//     try
//     {
//         // Deserialize the ScriptModule from a file using torch::jit::load().
//         module = torch::jit::load(modelPath, deviceString);
//     }
//     catch (const c10::Error &e)
//     {
//         std::cerr << "error loading the model\n";
//         return;
//     }

//     size_t binaryFileSize = io::FileSize(inputPath);
//     uint8_t *hInputArr;
//     cudaMallocHost(&hInputArr, binaryFileSize);
//     io::read_binary_to_array<uint8_t>(inputPath, hInputArr, binaryFileSize);

// #pragma omp parallel num_threads(4)
// {
//     int threadIdx = omp_get_thread_num();

//     uint8_t *dInputArr;
//     cudaMallocAsync(&dInputArr, binaryFileSize, stream);
//     cudaMemcpyAsync(dInputArr, hInputArr, binaryFileSize, cudaMemcpyHostToDevice, stream);

//     float *dInputArrFloat;
//     cudaMallocAsync(&dInputArrFloat, binaryFileSize * sizeof(float), stream);

//     int threadsPerBlock = 256;
//     int blocksPerGrid = (binaryFileSize + threadsPerBlock - 1) / threadsPerBlock;

//     convertUint8ToNormalizedFloat<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dInputArr, dInputArrFloat, binaryFileSize);

//     cudaStreamSynchronize(stream);

//     cudaFreeAsync(dInputArr, stream);

//     uint32_t x = 2000;
//     uint32_t y = 2000;

//     auto dims = torch::IntArrayRef{1, 3, x, y};
//     auto inputTensor = torch::from_blob(dInputArrFloat, dims, deviceString);

//     // Create a vector of inputs.
//     std::vector<torch::jit::IValue> inferenceInputVec;
//     inferenceInputVec.push_back(inputTensor);

//     // Execute the model and turn its output into a tensor.
//     at::Tensor outputTensor = module.forward(inferenceInputVec).toTensor();

//     auto dInferenceOutput = outputTensor.data_ptr<float>();
//     auto dInferenceOutputSize = outputTensor.sizes();
//     size_t dInferenceOutputSizeTotal = dInferenceOutputSize[0] * dInferenceOutputSize[1] * dInferenceOutputSize[2] * dInferenceOutputSize[3];

//     int8_t *dQuantizedOutput;
//     cudaMallocAsync(&dQuantizedOutput, dInferenceOutputSizeTotal * sizeof(uint8_t), stream);

//     // Kernel launch parameters
//     threadsPerBlock = 256;
//     blocksPerGrid = (dInferenceOutputSizeTotal + threadsPerBlock - 1) / threadsPerBlock;

//     quantize<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dInferenceOutput, dQuantizedOutput, dInferenceOutputSizeTotal);

//     uint32_t *dToWriteBack;
//     cudaMallocAsync(&dToWriteBack, sizeof(uint8_t) * (dInferenceOutputSizeTotal / 4 + 1) * 4, stream);

//     cudaMemcpyAsync(dToWriteBack, &x, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
//     cudaMemcpyAsync(dToWriteBack + 1, &y, sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

//     cudaMemcpyAsync(dToWriteBack + 2, &dInferenceOutputSize[1], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
//     cudaMemcpyAsync(dToWriteBack + 3, &dInferenceOutputSize[2], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);
//     cudaMemcpyAsync(dToWriteBack + 4, &dInferenceOutputSize[3], sizeof(uint32_t), cudaMemcpyHostToDevice, stream);

//     uint32_t gpulzCompedSize = 0;

//     gpulz::sparseGpulzComp(dQuantizedOutput, dToWriteBack, &gpulzCompedSize, dInferenceOutputSizeTotal, gpuIdx, stream);

//     cudaStreamSynchronize(stream);
// }

//     uint8_t *hOutput;
//     cudaMallocHost(&hOutput, gpulzCompedSize + 5 * sizeof(uint32_t));
//     cudaMemcpyAsync(hOutput, dToWriteBack, gpulzCompedSize + 5 * sizeof(uint32_t), cudaMemcpyDeviceToHost, stream);

//     cudaStreamSynchronize(stream);

//     io::write_array_to_binary<uint8_t>(outputPath, hOutput, gpulzCompedSize + 5 * sizeof(uint32_t));

//     cudaFreeHost(hInputArr);

//     cudaFree(dInputArrFloat);
//     cudaFree(dQuantizedOutput);
//     cudaFree(dToWriteBack);

//     auto end = std::chrono::high_resolution_clock::now();

//     float compressionRatio = (float)binaryFileSize / ((float)gpulzCompedSize + 5.0f * sizeof(uint32_t));
//     std::cout << "Compression ratio: " << compressionRatio << std::endl;

//     // Calculate elapsed time in milliseconds
//     auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
//     // Output the time elapsed
//     std::cout << "Time taken for operation: " << duration.count() << " milliseconds." << std::endl;

//     return;
// }

// void ompDecompress(const std::string &modelPath, const std::string &inputPath, const std::string &outputPath)
// {
//     std::cout << "Decompressing..." << std::endl;
//     std::cout << "Input: " << inputPath << std::endl;
//     std::cout << "Model: " << modelPath << std::endl;
//     std::cout << "Output: " << outputPath << std::endl;

//     auto start = std::chrono::high_resolution_clock::now();

//     int gpuIdx = 0;
//     cudaSetDevice(gpuIdx);

//     at::cuda::CUDAStream myStream = at::cuda::getStreamFromPool(false, gpuIdx);
//     at::cuda::setCurrentCUDAStream(myStream);

//     cudaStream_t stream = myStream.stream();

//     const std::string deviceString = "cuda:" + std::to_string(gpuIdx);

//     uint32_t x = 0;
//     uint32_t y = 0;

//     uint32_t dInferenceOutputSize0 = 0;
//     uint32_t dInferenceOutputSize1 = 0;
//     uint32_t dInferenceOutputSize2 = 0;

//     uint32_t *hInputArr;
//     size_t binaryFileSize = io::FileSize(inputPath);
//     cudaMallocHost(&hInputArr, binaryFileSize);
//     io::read_binary_to_array<uint32_t>(inputPath, hInputArr, binaryFileSize / sizeof(uint32_t));

//     x = hInputArr[0];
//     y = hInputArr[1];

//     dInferenceOutputSize0 = hInputArr[2];
//     dInferenceOutputSize1 = hInputArr[3];
//     dInferenceOutputSize2 = hInputArr[4];

//     uint8_t *dCompressedOutput;
//     cudaMallocAsync(&dCompressedOutput, binaryFileSize - sizeof(uint32_t) * 5, stream);
//     cudaMemcpyAsync(dCompressedOutput, hInputArr + 5, binaryFileSize - sizeof(uint32_t) * 5, cudaMemcpyHostToDevice, stream);

//     INPUT_TYPE *dDecompedOutput;
//     cudaMallocAsync(&dDecompedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 * sizeof(INPUT_TYPE), stream);

//     gpulz::decompress(dCompressedOutput, dDecompedOutput, gpuIdx, stream);

//     float *dDequantizedOutput;
//     cudaMallocAsync(&dDequantizedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 * sizeof(float), stream);

//     // Kernel launch parameters
//     int threadsPerBlock = 256;
//     int blocksPerGrid = (dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2 + threadsPerBlock - 1) / threadsPerBlock;

//     dequantize<<<blocksPerGrid, threadsPerBlock, 0, stream>>>(dDecompedOutput, dDequantizedOutput, dInferenceOutputSize0 * dInferenceOutputSize1 * dInferenceOutputSize2);

//     cudaStreamSynchronize(stream);

//     auto dims = torch::IntArrayRef{1, dInferenceOutputSize0, dInferenceOutputSize1, dInferenceOutputSize2};
//     auto inputTensor = torch::from_blob(dDequantizedOutput, dims, deviceString);

//     torch::jit::script::Module synthesisModel;
//     try
//     {
//         // Deserialize the ScriptModule from a file using torch::jit::load().
//         synthesisModel = torch::jit::load(modelPath, deviceString);
//     }
//     catch (const c10::Error &e)
//     {
//         std::cerr << "error loading the model\n";
//         return;
//     }

//     // Create a vector of inputs.
//     std::vector<torch::jit::IValue> synthesisModelInputs;
//     synthesisModelInputs.push_back(inputTensor);

//     // Execute the model and turn its output into a tensor.
//     at::Tensor tmp_output = synthesisModel.forward(synthesisModelInputs).toTensor();
//     auto tmp_output_size = tmp_output.sizes();

//     auto dSynthesisOutput = tmp_output.data_ptr<float>();

//     float *hOutput;
//     cudaMallocHost(&hOutput, 3 * x * y * sizeof(float));
//     cudaMemcpyAsync(hOutput, dSynthesisOutput, 3 * x * y * sizeof(float), cudaMemcpyDeviceToHost, stream);

//     cudaStreamSynchronize(stream);

//     io::write_array_to_binary<float>(outputPath, hOutput, 3 * x * y);

//     cudaFreeHost(hInputArr);
//     cudaFreeHost(hOutput);

//     cudaFree(dCompressedOutput);
//     cudaFree(dDecompedOutput);
//     cudaFree(dDequantizedOutput);

//     auto end = std::chrono::high_resolution_clock::now();

//     // Calculate elapsed time in milliseconds
//     auto duration = std::chrono::duration_cast<std::chrono::milliseconds>(end - start);
    
//     // Output the time elapsed
//     std::cout << "Time taken for operation: " << duration.count() << " milliseconds." << std::endl;

//     return;
// }

void printHelp()
{
    std::cout << "Usage: program [options]\n"
              << "Options:\n"
              << "  -h        Display this help message and exit\n"
              << "  -m <arg>  the path to the model\n"
              << "  -c to launch compression\n"
              << "  -d to launch decompression\n"
              << "  -i <arg>  path to the input file\n"
              << "  -o <arg>  path to the output file\n"
              << std::endl;
}

int main(int argc, char *argv[])
{
    std::string mValue, iValue, oValue;
    bool compressionEnabled = false;
    bool decompressionEnabled = false;
    bool helpRequested = false;
    int opt;

    // ':' after an option indicates that it expects a value. No ':' means no value expected.
    while ((opt = getopt(argc, argv, "hm:cdi:o:")) != -1)
    {
        switch (opt)
        {
        case 'h':
            helpRequested = true;
            break;
        case 'm':
            mValue = optarg;
            break;
        case 'c':
            compressionEnabled = true;
            break;
        case 'd':
            decompressionEnabled = true;
            break;
        case 'i':
            iValue = optarg;
            break;
        case 'o':
            oValue = optarg;
            break;
        case '?': // Option not recognized
            // getopt automatically prints an error message, so we might want to return an error code
            return 1;
        default:
            // Unhandled options; this should not happen.
            break;
        }
    }

    // Check if help was requested. If so, display help and exit.
    if (helpRequested)
    {
        printHelp();
        return 0; // Exit after displaying help
    }

    if (compressionEnabled && decompressionEnabled)
    {
        std::cerr << "Error: cannot enable both compression and decompression at the same time" << std::endl;
        return 1;
    }
    if (!compressionEnabled && !decompressionEnabled)
    {
        std::cerr << "Error: must enable either compression or decompression" << std::endl;
        return 1;
    }
    if (compressionEnabled)
    {
        if (mValue.empty() || iValue.empty() || oValue.empty())
        {
            std::cerr << "Error: missing required arguments for compression" << std::endl;
            return 1;
        }
        compress(mValue, iValue, oValue);
    }
    if (decompressionEnabled)
    {
        if (mValue.empty() || iValue.empty() || oValue.empty())
        {
            std::cerr << "Error: missing required arguments for decompression" << std::endl;
            return 1;
        }
        decompress(mValue, iValue, oValue);
    }

    return 0;
}