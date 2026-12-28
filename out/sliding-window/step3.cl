#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__kernel void r_256_32_4_16_4(__global uchar* data0_32768, __global half* data1_2097152) {
  uchar buf0[4];
  int gidx0 = get_group_id(0); /* 256 */
  int lidx0 = get_local_id(0); /* 32 */
  *(buf0+0) = ((uchar)(0u));
  *(buf0+1) = ((uchar)(0u));
  *(buf0+2) = ((uchar)(0u));
  *(buf0+3) = ((uchar)(0u));
  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    int alu4 = ((gidx0<<13)+(lidx0<<8)+(Lidx0<<2));
    half4 val0 = (*((__global half4*)((data1_2097152+(alu4+128)))));
    half4 val1 = (*((__global half4*)((data1_2097152+(alu4+192)))));
    half4 val2 = (*((__global half4*)((data1_2097152+(alu4+64)))));
    half4 val3 = (*((__global half4*)((data1_2097152+alu4))));
    *(buf0+0) = ((uchar)((((*(buf0+0))!=((uchar)(0u)))|(val3.x==((half)(INFINITY)))|(val3.x==((half)(-INFINITY)))|(val3.x!=val3.x)|(val3.y==((half)(INFINITY)))|(val3.y==((half)(-INFINITY)))|(val3.y!=val3.y)|(val3.z==((half)(INFINITY)))|(val3.z==((half)(-INFINITY)))|(val3.z!=val3.z)|(val3.w==((half)(INFINITY)))|(val3.w==((half)(-INFINITY)))|(val3.w!=val3.w))));
    *(buf0+1) = ((uchar)((((*(buf0+1))!=((uchar)(0u)))|(val2.x==((half)(INFINITY)))|(val2.x==((half)(-INFINITY)))|(val2.x!=val2.x)|(val2.y==((half)(INFINITY)))|(val2.y==((half)(-INFINITY)))|(val2.y!=val2.y)|(val2.z==((half)(INFINITY)))|(val2.z==((half)(-INFINITY)))|(val2.z!=val2.z)|(val2.w==((half)(INFINITY)))|(val2.w==((half)(-INFINITY)))|(val2.w!=val2.w))));
    *(buf0+2) = ((uchar)((((*(buf0+2))!=((uchar)(0u)))|(val0.x==((half)(INFINITY)))|(val0.x==((half)(-INFINITY)))|(val0.x!=val0.x)|(val0.y==((half)(INFINITY)))|(val0.y==((half)(-INFINITY)))|(val0.y!=val0.y)|(val0.z==((half)(INFINITY)))|(val0.z==((half)(-INFINITY)))|(val0.z!=val0.z)|(val0.w==((half)(INFINITY)))|(val0.w==((half)(-INFINITY)))|(val0.w!=val0.w))));
    *(buf0+3) = ((uchar)((((*(buf0+3))!=((uchar)(0u)))|(val1.x==((half)(INFINITY)))|(val1.x==((half)(-INFINITY)))|(val1.x!=val1.x)|(val1.y==((half)(INFINITY)))|(val1.y==((half)(-INFINITY)))|(val1.y!=val1.y)|(val1.z==((half)(INFINITY)))|(val1.z==((half)(-INFINITY)))|(val1.z!=val1.z)|(val1.w==((half)(INFINITY)))|(val1.w==((half)(-INFINITY)))|(val1.w!=val1.w))));
  }
  int alu10 = ((gidx0<<7)+(lidx0<<2));
  *(data0_32768+(alu10+1)) = ((uchar)(((*(buf0+1))!=((uchar)(0u)))));
  *(data0_32768+(alu10+2)) = ((uchar)(((*(buf0+2))!=((uchar)(0u)))));
  *(data0_32768+(alu10+3)) = ((uchar)(((*(buf0+3))!=((uchar)(0u)))));
  *(data0_32768+alu10) = ((uchar)(((*(buf0+0))!=((uchar)(0u)))));
}