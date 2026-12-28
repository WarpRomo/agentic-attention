#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16))) __kernel void r_8192_4_16_16_4(__global half* data0_32768, __global half* data1_33554432, __global half* data2_32768) {
  float buf0[1];
  float buf1[1];
  __attribute__ ((aligned (16))) __local float buf2[64];
  int gidx0 = get_group_id(0); /* 8192 */
  int lidx1 = get_local_id(1); /* 4 */
  int alu0 = ((gidx0<<2)+lidx1);
  half val0 = (*(data2_32768+alu0));
  int lidx0 = get_local_id(0); /* 16 */
  *(buf0+0) = 0.0f;
  for (int Lidx0 = 0; Lidx0 < 16; Lidx0++) {
    half4 val1 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)(data1_33554432+((gidx0<<12)+(lidx1<<10)+(Lidx0<<6)))));
    *(buf0+0) = ((*(buf0+0))+((float)(((half)(exp2((((float)((val1.x+val0)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val1.y+val0)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val1.z+val0)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val1.w+val0)))*1.4426950216293335f)))))));
  }
  int alu4 = (lidx1<<4);
  *(buf2+(alu4+lidx0)) = (*(buf0+0));
  barrier(CLK_LOCAL_MEM_FENCE);
  *(buf1+0) = 0.0f;
  for (int Lidx99 = 0; Lidx99 < 16; Lidx99++) {
    float val2 = (*(buf2+(alu4+Lidx99)));
    *(buf1+0) = ((*(buf1+0))+val2);
  }
  if ((lidx0==0)) {
    *(data0_32768+alu0) = (1/((half)((*(buf1+0)))));
  }
}