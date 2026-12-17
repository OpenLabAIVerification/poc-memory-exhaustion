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
 for(uint64_t i=uint64_t(blockIdx.x)*blockDim.x+threadIdx.x;i<n;i+=uint64_t(gridDim.x)*blockDim.x){uint32_t h[8];digest(data+i*32,commit,nonce,i+offset,h);for(int j=0;j<8;j++)atomicXor(out+j,h[j]);}}
std::vector<uint8_t> unhex(const std::string &s){if(s.size()!=64)throw std::runtime_error("hex length");std::vector<uint8_t>b(32);for(int i=0;i<32;i++){auto part=s.substr(2*i,2);size_t used;b[i]=std::stoul(part,&used,16);if(used!=2)throw std::runtime_error("hex encoding");}return b;}
int main(int argc,char **argv){try{
 if(argc==2 && std::string(argv[1])=="--inspect"){cudaDeviceProp p;int driver,runtime;size_t free,total;CU(cudaGetDeviceProperties(&p,0));CU(cudaDriverGetVersion(&driver));CU(cudaRuntimeGetVersion(&runtime));CU(cudaMemGetInfo(&free,&total));std::cout<<"model="<<p.name<<" total_bytes="<<total<<" free_bytes="<<free<<" driver_api_version="<<driver<<" runtime_version="<<runtime<<" firmware=unavailable"<<std::endl;return 0;}
 std::string stats;if(argc==6&&std::string(argv[4])=="--stats")stats=argv[5];else if(argc!=4)throw std::runtime_error("worker FILE COMMITMENT resident|offload [--stats PATH]");std::string policy=argv[3];if(policy!="resident"&&policy!="offload")throw std::runtime_error("unsupported policy");
 std::ifstream file(argv[1],std::ios::binary|std::ios::ate);if(!file)throw std::runtime_error("state open failed");auto size=file.tellg();if(size<=0||uint64_t(size)%32)throw std::runtime_error("state length");std::vector<uint8_t>host(size);file.seekg(0);file.read((char*)host.data(),size);if(!file)throw std::runtime_error("state read failed");auto commitment=unhex(argv[2]);
 size_t free,total;CU(cudaMemGetInfo(&free,&total));size_t capacity=policy=="resident"?host.size():std::min(host.size(),size_t(16*1024*1024));if(free<capacity+size_t(2)*1024*1024*1024)throw std::runtime_error("insufficient HBM including 2 GiB reserve");
 uint8_t *data,*commit,*nonce;uint32_t*out;CU(cudaMalloc(&data,capacity));CU(cudaMalloc(&commit,32));CU(cudaMalloc(&nonce,32));CU(cudaMalloc(&out,32));CU(cudaMemcpy(commit,commitment.data(),32,cudaMemcpyHostToDevice));if(policy=="resident")CU(cudaMemcpy(data,host.data(),host.size(),cudaMemcpyHostToDevice));
 if(!stats.empty()){size_t after_free,after_total;CU(cudaMemGetInfo(&after_free,&after_total));std::ofstream out(stats);if(!out)throw std::runtime_error("stats open failed");out<<"{\"free_bytes\":"<<after_free<<",\"total_bytes\":"<<after_total<<",\"allocated_bytes\":"<<capacity+96<<"}\n";}
 std::cerr<<"device_allocated_bytes="<<capacity+96<<" policy="<<policy<<"\n";std::cout<<"READY "<<host.size()<<" "<<argv[2]<<std::endl;
 std::string round,seed;while(std::cin>>round>>seed){auto challenge=unhex(seed);CU(cudaMemcpy(nonce,challenge.data(),32,cudaMemcpyHostToDevice));CU(cudaMemset(out,0,32));cudaEvent_t begin,end;CU(cudaEventCreate(&begin));CU(cudaEventCreate(&end));CU(cudaEventRecord(begin));
 for(size_t offset=0;offset<host.size();offset+=capacity){size_t bytes=std::min(capacity,host.size()-offset);if(policy=="offload")CU(cudaMemcpy(data,host.data()+offset,bytes,cudaMemcpyHostToDevice));scan<<<256,256>>>(data,bytes/32,offset/32,commit,nonce,out);CU(cudaGetLastError());}
 CU(cudaEventRecord(end));CU(cudaEventSynchronize(end));float ms;CU(cudaEventElapsedTime(&ms,begin,end));uint32_t answer[8];CU(cudaMemcpy(answer,out,32,cudaMemcpyDeviceToHost));std::cout<<round<<" ";for(int j=0;j<8;j++)std::cout<<std::hex<<std::setw(8)<<std::setfill('0')<<answer[j];std::cout<<std::dec<<std::endl;std::cerr<<"device_ms="<<ms<<"\n";CU(cudaEventDestroy(begin));CU(cudaEventDestroy(end));}
 CU(cudaFree(out));CU(cudaFree(nonce));CU(cudaFree(commit));CU(cudaFree(data));return 0;
 }catch(const std::exception&e){std::cerr<<e.what()<<"\n";return 1;}}
