#pragma OPENCL EXTENSION cl_khr_fp16 : enable
__attribute__((intel_reqd_sub_group_size(16))) __kernel void r_32_256_4_16_8_28220if20282828r52A128293C28r22A42Br42B129297C5B05D2920else20029_4(__global half* data0_32768, __global half* data1_33554432, __global half* data2_32768, __global uchar* data3_1) {
  float buf0[1];
  float buf1[1];
  __attribute__ ((aligned (16))) __local float buf2[64];
  uchar val0 = (*(data3_1+0));
  int gidx0 = get_group_id(0); /* 256 */
  int gidx1 = get_group_id(1); /* 32 */
  int lidx1 = get_local_id(1); /* 4 */
  int alu0 = ((gidx0<<2)+lidx1);
  int alu1 = (alu0+(gidx1<<10));
  half val1 = (*(data2_32768+alu1));
  int lidx0 = get_local_id(0); /* 16 */
  *(buf0+0) = 0.0f;
  for (int Lidx5 = 0; Lidx5 < 8; Lidx5++) {
    int alu3 = (Lidx5<<7);
    int alu4 = (((alu3<(alu0+1))|(val0!=((uchar)(0u))))?2:0);
    for (int Lidx6 = 0; Lidx6 < alu4; Lidx6++) {
      half4 val2 = as_half4(intel_sub_group_block_read_us4((const __global ushort*)(data1_33554432+(alu3+(Lidx6<<6)+(gidx0<<12)+(lidx1<<10)+(gidx1<<20)))));
      *(buf0+0) = ((*(buf0+0))+((float)(((half)(exp2((((float)((val2.x+val1)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val2.y+val1)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val2.z+val1)))*1.4426950216293335f))))))+((float)(((half)(exp2((((float)((val2.w+val1)))*1.4426950216293335f)))))));
    }
  }
  int alu8 = (lidx1<<4);
  *(buf2+(alu8+lidx0)) = (*(buf0+0));
  barrier(CLK_LOCAL_MEM_FENCE);
  *(buf1+0) = 0.0f;
  for (int Lidx99 = 0; Lidx99 < 16; Lidx99++) {
    float val3 = (*(buf2+(alu8+Lidx99)));
    *(buf1+0) = ((*(buf1+0))+val3);
  }
  if ((lidx0==0)) {
    *(data0_32768+alu1) = (1/((half)((*(buf1+0)))));
  }
}