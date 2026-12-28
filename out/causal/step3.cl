#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16))) __kernel void r_8192_4_16_2_4(__global uchar* data0_32768, __global half* data1_4194304) {
  uchar buf0[1];
  uchar buf1[1];
  __attribute__ ((aligned (16))) __local uchar buf2[64];
  int gidx0 = get_group_id(0); /* 8192 */
  int lidx0 = get_local_id(0); /* 16 */
  int lidx1 = get_local_id(1); /* 4 */
  *(buf0+0) = ((uchar)(0u));
  for (int Lidx0 = 0; Lidx0 < 2; Lidx0++) {
    half4 val0 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)(data1_4194304+((gidx0<<9)+(lidx1<<7)+(Lidx0<<6)))));
    *(buf0+0) = ((uchar)((((*(buf0+0))!=((uchar)(0u)))|(val0.x==((half)(INFINITY)))|(val0.x==((half)(-INFINITY)))|(val0.x!=val0.x)|(val0.y==((half)(INFINITY)))|(val0.y==((half)(-INFINITY)))|(val0.y!=val0.y)|(val0.z==((half)(INFINITY)))|(val0.z==((half)(-INFINITY)))|(val0.z!=val0.z)|(val0.w==((half)(INFINITY)))|(val0.w==((half)(-INFINITY)))|(val0.w!=val0.w))));
  }
  int alu3 = (lidx1<<4);
  *(buf2+(alu3+lidx0)) = ((uchar)(((*(buf0+0))!=((uchar)(0u)))));
  barrier(CLK_LOCAL_MEM_FENCE);
  *(buf1+0) = ((uchar)(0u));
  for (int Lidx99 = 0; Lidx99 < 16; Lidx99++) {
    uchar val1 = (*(buf2+(alu3+Lidx99)));
    *(buf1+0) = ((uchar)((((*(buf1+0))!=((uchar)(0u)))|(val1!=((uchar)(0u))))));
  }
  if ((lidx0==0)) {
    *(data0_32768+((gidx0<<2)+lidx1)) = ((uchar)(((*(buf1+0))!=((uchar)(0u)))));
  }
}