#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void E_256_32_4(__global uchar* data0_32768, __global half* data1_32768) {
  int gidx0 = get_group_id(0); /* 256 */
  int lidx0 = get_local_id(0); /* 32 */
  int alu0 = ((gidx0<<7)+(lidx0<<2));
  half4 val0 = (*((__global half4*)((data1_32768+alu0))));
  *(data0_32768+(alu0+1)) = ((uchar)(((val0.y==((half)(INFINITY)))|(val0.y==((half)(-INFINITY)))|(val0.y!=val0.y))));
  *(data0_32768+(alu0+2)) = ((uchar)(((val0.z==((half)(INFINITY)))|(val0.z==((half)(-INFINITY)))|(val0.z!=val0.z))));
  *(data0_32768+(alu0+3)) = ((uchar)(((val0.w==((half)(INFINITY)))|(val0.w==((half)(-INFINITY)))|(val0.w!=val0.w))));
  *(data0_32768+alu0) = ((uchar)(((val0.x==((half)(INFINITY)))|(val0.x==((half)(-INFINITY)))|(val0.x!=val0.x))));
}