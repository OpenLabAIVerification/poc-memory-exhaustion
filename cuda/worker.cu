#include <cuda_runtime.h>
#include <fstream>
#include <iostream>
#include <vector>
#include <string>
#include <stdexcept>
#include <iomanip>
#include "sha.cuh"
#define CU(call) do{cudaError_t e=(call);if(e!=cudaSuccess)throw std::runtime_error(cudaGetErrorString(e));}while(0)
__global__ void scan(const uint8_t *data,uint64_t n,uint64_t offset,const uint8_t *commit,const uint8_t *nonce,uint32_t *out){
 // Accumulate in registers per thread, reduce in shared memory, one atomicXor per block per word.
 __shared__ uint32_t part[8*256];uint32_t acc[8]={0,0,0,0,0,0,0,0};
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x){uint32_t h[8];digest(data+i*32,commit,nonce,i+offset,h);for(int j=0;j<8;j++)acc[j]^=h[j];}
 for(int j=0;j<8;j++)part[threadIdx.x*8+j]=acc[j];__syncthreads();
 for(unsigned stride=blockDim.x>>1;stride>0;stride>>=1){if(threadIdx.x<stride){for(int j=0;j<8;j++)part[threadIdx.x*8+j]^=part[(threadIdx.x+stride)*8+j];}__syncthreads();}
 if(threadIdx.x==0){for(int j=0;j<8;j++)atomicXor(out+j,part[j]);}}
std::vector<uint8_t> unhex(const std::string &s){if(s.size()!=64)throw std::runtime_error("hex length");std::vector<uint8_t>b(32);for(int i=0;i<32;i++){auto part=s.substr(2*i,2);size_t used;b[i]=std::stoul(part,&used,16);if(used!=2)throw std::runtime_error("hex encoding");}return b;}
int main(int argc,char **argv){try{
 if(argc==3 && std::string(argv[1])=="--probe"){size_t size=std::stoull(argv[2]),free,total;uint8_t *data,*commit,*nonce;uint32_t*out;CU(cudaFree(0));CU(cudaMalloc(&commit,32));CU(cudaMalloc(&nonce,32));CU(cudaMalloc(&out,32));cudaEvent_t event;CU(cudaEventCreate(&event));CU(cudaMalloc(&data,size));CU(cudaMemset(data,0,size));CU(cudaMemset(commit,0,32));CU(cudaMemset(nonce,0,32));CU(cudaMemset(out,0,32));scan<<<1,1>>>(data,1,0,commit,nonce,out);CU(cudaGetLastError());CU(cudaDeviceSynchronize());CU(cudaMemGetInfo(&free,&total));std::cout<<"state_bytes="<<size<<" free_bytes="<<free<<" total_bytes="<<total<<std::endl;CU(cudaFree(data));CU(cudaFree(commit));CU(cudaFree(nonce));CU(cudaFree(out));CU(cudaEventDestroy(event));return 0;}
 if(argc==2 && std::string(argv[1])=="--inspect"){cudaDeviceProp p;int driver,runtime;size_t free,total;CU(cudaGetDeviceProperties(&p,0));CU(cudaDriverGetVersion(&driver));CU(cudaRuntimeGetVersion(&runtime));CU(cudaMemGetInfo(&free,&total));std::cout<<"model="<<p.name<<" total_bytes="<<total<<" free_bytes="<<free<<" driver_api_version="<<driver<<" runtime_version="<<runtime<<" firmware=unavailable"<<std::endl;return 0;}
 if(argc<4 || argc>7)throw std::runtime_error("worker FILE COMMITMENT resident|offload");std::string policy=argv[3];if(policy!="resident"&&policy!="offload"&&policy!="partial")throw std::runtime_error("unsupported policy");
 std::ifstream file(argv[1],std::ios::binary|std::ios::ate);if(!file)throw std::runtime_error("state open failed");auto size=file.tellg();if(size<=0||uint64_t(size)%32)throw std::runtime_error("state length");if(argc>=5){auto prefix=std::stoull(argv[4]);if(prefix==0 || prefix%32 || prefix>uint64_t(size))throw std::runtime_error("invalid prefix");size=std::streampos(prefix);}std::vector<uint8_t>host(size);file.seekg(0);file.read((char*)host.data(),size);if(!file)throw std::runtime_error("state read failed");auto commitment=unhex(argv[2]);
 size_t free,total;CU(cudaMemGetInfo(&free,&total));size_t capacity=policy=="resident"?host.size():std::min(host.size(),size_t(16*1024*1024));size_t reserve=argc>=6?std::stoull(argv[5]):size_t(2)*1024*1024*1024;size_t retained=0;uint8_t *resident=nullptr;if(policy=="partial"){if(argc!=7)throw std::runtime_error("partial requires offloaded bytes");size_t spill=std::stoull(argv[6]);if(!spill||spill>host.size()||spill%32)throw std::runtime_error("invalid offloaded bytes");retained=host.size()-spill;capacity=std::min(spill,size_t(16*1024*1024));}if(free<retained+capacity+96+reserve)throw std::runtime_error("insufficient HBM for buffers and configured reserve");
 uint8_t *data,*commit,*nonce;uint32_t*out;CU(cudaMalloc(&data,capacity));if(retained){CU(cudaMalloc(&resident,retained));CU(cudaMemcpy(resident,host.data(),retained,cudaMemcpyHostToDevice));}CU(cudaMalloc(&commit,32));CU(cudaMalloc(&nonce,32));CU(cudaMalloc(&out,32));CU(cudaMemcpy(commit,commitment.data(),32,cudaMemcpyHostToDevice));if(policy=="resident")CU(cudaMemcpy(data,host.data(),host.size(),cudaMemcpyHostToDevice));
 CU(cudaMemGetInfo(&free,&total));std::cerr<<"remaining_bytes="<<free<<" total_bytes="<<total<<" device_allocated_bytes="<<retained+capacity+96<<" policy="<<policy<<"\n";std::cout<<"READY "<<host.size()<<" "<<argv[2]<<std::endl;
 std::string round,seed;while(std::cin>>round>>seed){auto challenge=unhex(seed);CU(cudaMemcpy(nonce,challenge.data(),32,cudaMemcpyHostToDevice));CU(cudaMemset(out,0,32));cudaEvent_t begin,end;CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));CU(cudaEventRecord(begin));
 if(retained){scan<<<256,256>>>(resident,retained/32,0,commit,nonce,out);CU(cudaGetLastError());}for(size_t offset=retained;offset<host.size();offset+=capacity){size_t bytes=std::min(capacity,host.size()-offset);if(policy!="resident")CU(cudaMemcpy(data,host.data()+offset,bytes,cudaMemcpyHostToDevice));scan<<<256,256>>>(data,bytes/32,offset/32,commit,nonce,out);CU(cudaGetLastError());}
 CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));float ms;CU(cudaEventElapsedTime(&ms,begin,end));uint32_t answer[8];CU(cudaMemcpy(answer,out,32,cudaMemcpyDeviceToHost));std::cout<<round<<" ";for(int j=0;j<8;j++)std::cout<<std::hex<<std::setw(8)<<std::setfill('0')<<answer[j];std::cout<<std::dec<<std::endl;std::cerr<<"device_ms="<<ms<<"\n";CU(cudaEventDestroy(begin));CU(cudaEventDestroy(end));}
 if(resident)CU(cudaFree(resident));CU(cudaFree(out));CU(cudaFree(nonce));CU(cudaFree(commit));CU(cudaFree(data));return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
