#pragma once
#include <Wire.h>
#include <math.h>
#include <freertos/FreeRTOS.h>
#include <freertos/task.h>
#include <freertos/queue.h>
#include <atomic>

// Independently poll the two I2C controllers on core 0. Only the Arduino
// loop writes to Serial, so ADC and IMU lines cannot interleave.
struct ImuFrame {
  uint32_t sequence;
  uint32_t startUs;
  uint8_t mask;
  float values[18];
  char line[256];
  uint16_t length;
};
static TwoWire *const imuBuses[3]={&Wire,&Wire,&Wire1};
static const uint8_t imuAddresses[3]={0x68,0x69,0x68};
static std::atomic<bool> imuConfigured[3]{};
static std::atomic<uint32_t> imuReadFailures[3]{},imuReadRetries[3]{};
static QueueHandle_t imuQueue=nullptr;
static TaskHandle_t imuTaskHandle=nullptr;
enum ImuReadError:uint8_t { IMU_OK,IMU_TX,IMU_SHORT,IMU_BUFFER,IMU_ZERO,IMU_REPEATED };
static std::atomic<uint32_t> imuErrors[3][6]{};
static std::atomic<uint8_t> imuLastError[3]{},imuLastWireCode[3]{};
static std::atomic<bool> imuProbeRequested{false};
// Explicit bench maintenance only; no silent reset during acquisition.
static std::atomic<bool> imuMaintenanceFinished{false};
// The shared two-module bus uses a conservative bitrate; native polling stays
// at 100 Hz. F/L remain available for explicit, measured bench comparisons.
static std::atomic<uint32_t> imuMaintenanceHz{0},imuBus0Hz{50000};
static uint32_t imuMaintenanceEpoch=0;
struct ImuDiagnosticLine {char text[256];};
static QueueHandle_t imuDiagnosticQueue=nullptr;
static bool imuReadError(int index,ImuReadError error,uint8_t code=0){
  imuLastError[index]=error;imuLastWireCode[index]=code;++imuErrors[index][error];return false;
}

static bool imuWrite(int index,uint8_t reg,uint8_t value) {
  TwoWire &bus=*imuBuses[index];
  bus.beginTransmission(imuAddresses[index]);bus.write(reg);bus.write(value);
  return bus.endTransmission()==0;
}
static bool imuRead(int index,uint8_t reg,uint8_t *out,uint8_t count) {
  TwoWire &bus=*imuBuses[index];
  bus.beginTransmission(imuAddresses[index]);bus.write(reg);
  uint8_t code=bus.endTransmission(false);
  if(code!=0)return imuReadError(index,IMU_TX,code);
  if(bus.requestFrom(imuAddresses[index],size_t(count),true)!=count){
    while(bus.available())bus.read();return imuReadError(index,IMU_SHORT);
  }
  if(bus.available()!=count){while(bus.available())bus.read();return imuReadError(index,IMU_BUFFER);}
  for(uint8_t i=0;i<count;++i){int value=bus.read();if(value<0)return imuReadError(index,IMU_BUFFER);out[i]=value;}
  // A complete zero register burst includes temperature as well as motion.
  // Retry this suspect bus result; do not turn it into a valid stationary pose.
  if(reg==0x3B&&count==14){
    bool allZero=true;for(uint8_t j=0;j<14;++j)allZero &= out[j]==0;
    if(allZero)return imuReadError(index,IMU_ZERO);
  }
  // Repeated 0xFF/0xFE gyro bytes were observed on the bench. Treat these
  // implausible sentinel patterns as suspect and retry, never as live motion.
  if(reg==0x3B&&count==14&&(out[8]==0xFF||out[8]==0xFE)){
    bool repeated=true;for(uint8_t j=9;j<14;++j)repeated &= out[j]==out[8];
    if(repeated)return imuReadError(index,IMU_REPEATED);
  }
  imuLastError[index]=IMU_OK;imuLastWireCode[index]=0;return true;
}
// All Wire operations, including diagnostics, stay on the acquisition task.
// Probe even an initially unconfigured sensor; do not equate configured=false
// with evidence that the device is still absent now.
static void probeIMUsOnCore0(){
  for(int i=0;i<3;++i){
    uint8_t id=0xFF,power[2]={0xFF,0xFF},config[4]={0xFF,0xFF,0xFF,0xFF};
    uint32_t at=micros();TwoWire &bus=*imuBuses[i];
    bus.beginTransmission(imuAddresses[i]);uint8_t ackCode=bus.endTransmission(true);
    bool who=imuRead(i,0x75,&id,1);
    uint8_t why=imuLastError[i],wireCode=imuLastWireCode[i];
    bool pwr=who&&imuRead(i,0x6B,power,2),cfg=who&&imuRead(i,0x19,config,4);
    ImuDiagnosticLine line{};
    snprintf(line.text,sizeof(line.text),"# IMU_PROBE sensor=%d bus=%d addr=0x%02X start_us=%lu configured=%u ack_code=%u who_ok=%u who=0x%02X error=%u wire_code=%u pwr_ok=%u pwr1=0x%02X pwr2=0x%02X cfg_ok=%u divider=0x%02X dlpf=0x%02X gyro=0x%02X accel=0x%02X\n",
      i+1,i==2?1:0,imuAddresses[i],(unsigned long)at,unsigned(imuConfigured[i].load()),ackCode,who,id,why,wireCode,pwr,power[0],power[1],cfg,config[0],config[1],config[2],config[3]);
    if(imuDiagnosticQueue)xQueueSend(imuDiagnosticQueue,&line,0);
  }
}
static void requestIMUProbe(){imuProbeRequested=true;}
static int16_t imuSigned16(const uint8_t *p) {
  return int16_t((uint16_t(p[0])<<8)|p[1]);
}
static void imuConfigurationLine(int index,uint8_t id,unsigned attempts,bool ok){
  ImuDiagnosticLine line{};
  snprintf(line.text,sizeof(line.text),"# IMU%d bus=%d address=0x%02X WHO_AM_I=0x%02X attempts=%u %s\n",
    index+1,index==2?1:0,imuAddresses[index],id,attempts,ok?"READY":"CONFIG_FAILED");
  if(imuDiagnosticQueue)xQueueSend(imuDiagnosticQueue,&line,0);else Serial.print(line.text);
}
static bool configureOneIMU(int index){
  uint8_t id=0;unsigned attempt=0;bool ok=false;
  imuConfigured[index]=false;
  // A transient boot NACK must not disable a module for the entire session.
  for(;attempt<3;++attempt){
    if(!imuRead(index,0x75,&id,1)||id!=0x68){delay(25);continue;}
    if(!imuWrite(index,0x6B,0x80)){delay(25);continue;}
    delay(100);
    if(!imuWrite(index,0x6B,0x01)){delay(25);continue;}
    delay(100);
    bool wrote=imuWrite(index,0x6C,0x00);
    wrote &= imuWrite(index,0x1A,0x03);wrote &= imuWrite(index,0x19,9);
    wrote &= imuWrite(index,0x1B,0x08);wrote &= imuWrite(index,0x1C,0x00);
    uint8_t power[2]{},config[4]{};
    ok=wrote&&imuRead(index,0x6B,power,2)&&imuRead(index,0x19,config,4)&&
      power[0]==0x01&&power[1]==0&&config[0]==9&&config[1]==3&&config[2]==8&&config[3]==0;
    if(ok)break;
    delay(25);
  }
  imuConfigured[index]=ok;
  imuConfigurationLine(index,id,attempt<3?attempt+1:3,ok);
  return ok;
}
static void configureIMUsOnCore0() {
  bool bus0=Wire.begin(1,2,imuBus0Hz),bus1=Wire1.begin(4,5,100000);
  Wire.setTimeOut(20);Wire1.setTimeOut(20);
  Serial.printf("# IMU_BUSES bus0=%u SDA=1 SCL=2 bus0_hz=%lu; bus1=%u SDA=4 SCL=5 bus1_hz=100000\n",bus0,(unsigned long)imuBus0Hz.load(),bus1);
  for(int i=0;i<3;++i){
    if(i<2?bus0:bus1)configureOneIMU(i);
  }
  // Retrying the same cached controller/device handle is not sufficient for
  // every startup miss. Reproduce explicit C recovery BEFORE publishing any
  // acquisition frames. Never perform this restart inside a live recording.
  for(unsigned pass=1;pass<=2;++pass){
    if(imuConfigured[0]&&imuConfigured[1]&&imuConfigured[2])break;
    Serial.printf("# IMU_INIT_RECOVERY pass=%u start_us=%lu previous=%u%u%u\n",pass,(unsigned long)micros(),
      unsigned(imuConfigured[0].load()),unsigned(imuConfigured[1].load()),unsigned(imuConfigured[2].load()));
    for(auto &configured:imuConfigured)configured=false;
    Wire.end();Wire1.end();delay(20);
    bus0=Wire.begin(1,2,imuBus0Hz);bus1=Wire1.begin(4,5,100000);
    Wire.setTimeOut(20);Wire1.setTimeOut(20);
    for(int i=0;i<3;++i)if(i<2?bus0:bus1)configureOneIMU(i);
  }
}
// Main loop emits BEGIN before requesting work. BLE must be disconnected;
// maintenance is never an automatically retried live acquisition operation.
static void requestIMUMaintenance(uint32_t hz){
  if(bleConnected){Serial.println("# IMU_MAINTENANCE REJECTED BLE_CONNECTED");return;}
  bool expected=false;
  if(!imuQueue||!imuMaintenanceBusy.compare_exchange_strong(expected,true)){
    Serial.println("# IMU_MAINTENANCE REJECTED BUSY");return;
  }
  if(bleConnected){imuMaintenanceBusy=false;Serial.println("# IMU_MAINTENANCE REJECTED BLE_CONNECTED");return;}
  if(!hz)hz=imuBus0Hz;
  ++imuMaintenanceEpoch;
  Serial.printf("# IMU_MAINTENANCE BEGIN epoch=%lu start_us=%lu bus0_hz=%lu bus1_hz=100000 BENCH_ONLY\n",
    (unsigned long)imuMaintenanceEpoch,(unsigned long)micros(),(unsigned long)hz);
  imuMaintenanceHz=hz;
}
static void maintainIMUsOnCore0(uint32_t hz){
  xQueueReset(imuQueue);xQueueReset(imuDiagnosticQueue);imuProbeRequested=false;
  for(auto &configured:imuConfigured)configured=false;
  // End/recreate the controllers and their cached IDF device handles. Do not
  // reassign GPIOs or addresses; bus 1 keeps its original 100 kHz rate.
  Wire.end();Wire1.end();delay(5);imuBus0Hz=hz;
  bool bus0=Wire.begin(1,2,hz),bus1=Wire1.begin(4,5,100000);
  Wire.setTimeOut(20);Wire1.setTimeOut(20);
  for(int i=0;i<3;++i)if(i<2?bus0:bus1)configureOneIMU(i);
  imuMaintenanceFinished=true;
}
// Allocate I2C interrupts on the acquisition core, away from the SPI loop.
static std::atomic<bool> imuInitDone{false};
static void imuInitTask(void *){configureIMUsOnCore0();imuInitDone=true;vTaskDelete(nullptr);}
static void initializeIMUs(){
  if(xTaskCreatePinnedToCore(imuInitTask,"I2CInit",6144,nullptr,1,nullptr,0)!=pdPASS){
    Serial.println("# ERROR IMU_INIT_TASK");return;
  }
  while(!imuInitDone)delay(1);
}
static void imuTask(void *) {
  TickType_t wake=xTaskGetTickCount();uint32_t sequence=0;
  for(;;){
    uint32_t hz=imuMaintenanceHz.exchange(0);
    if(hz){
      maintainIMUsOnCore0(hz);
      // Re-enter the request loop while the output task drains diagnostics.
      // A second request arriving just after END must be consumed rather than
      // mistaken for the previous operation still being busy.
      continue;
    }else if(imuMaintenanceBusy){
      // BEGIN is being emitted on the other core; the request follows it.
      // Do not wait for END before this task has consumed the request.
      delay(1);continue;
    }
    if(imuProbeRequested.exchange(false))probeIMUsOnCore0();
    const TickType_t period=pdMS_TO_TICKS(10),late=xTaskGetTickCount()-wake;
    if(late>=period){uint32_t skipped=late/period;sequence+=skipped;wake+=skipped*period;}
    ImuFrame frame{};frame.sequence=sequence++;frame.startUs=micros();
    for(float &value:frame.values)value=NAN;
    for(int i=0;i<3;++i){
      if(!imuConfigured[i])continue;
      uint8_t bytes[14];
      if(!imuRead(i,0x3B,bytes,14)){
        ++imuReadRetries[i];delayMicroseconds(200);
        if(!imuRead(i,0x3B,bytes,14)){++imuReadFailures[i];continue;}
      }
      for(int axis=0;axis<3;++axis){
        frame.values[i*6+axis]=imuSigned16(bytes+axis*2)/16384.0f;
        frame.values[i*6+axis+3]=imuSigned16(bytes+8+axis*2)/65.5f;
      }
      frame.mask|=1u<<i;
    }
    int used=snprintf(frame.line,sizeof(frame.line),"I,%lu,%lu,%u",(unsigned long)frame.sequence,(unsigned long)frame.startUs,frame.mask);
    for(float value:frame.values)used+=snprintf(frame.line+used,sizeof(frame.line)-used,",%.3f",value);
    frame.line[used++]='\n';frame.length=used;
    // Latest frame only. Any skipped host-output frame is visible in sequence.
    xQueueOverwrite(imuQueue,&frame);
    // A timed-out bus transaction/probe may overrun one or more polling slots.
    // Advance native sequence for missed slots; never emit a catch-up burst.
    vTaskDelayUntil(&wake,period);
  }
}
static void startIMUAcquisition() {
  imuQueue=xQueueCreate(1,sizeof(ImuFrame));
  imuDiagnosticQueue=xQueueCreate(8,sizeof(ImuDiagnosticLine));
  if(!imuQueue||!imuDiagnosticQueue){
    Serial.println("# ERROR IMU_QUEUE_ALLOCATION");
    if(imuQueue)vQueueDelete(imuQueue);if(imuDiagnosticQueue)vQueueDelete(imuDiagnosticQueue);
    imuQueue=nullptr;imuDiagnosticQueue=nullptr;return;
  }
  if(xTaskCreatePinnedToCore(imuTask,"IMU100Hz",6144,nullptr,1,&imuTaskHandle,0)!=pdPASS){
    Serial.println("# ERROR IMU_TASK_START");vQueueDelete(imuQueue);imuQueue=nullptr;
  }
}
static void serviceIMUOutput() {
  if(!imuQueue)return;
  ImuDiagnosticLine diagnostic;
  if(imuMaintenanceBusy){
    if(imuDiagnosticQueue&&xQueueReceive(imuDiagnosticQueue,&diagnostic,0)==pdTRUE)Serial.print(diagnostic.text);
    if(imuMaintenanceFinished&&uxQueueMessagesWaiting(imuDiagnosticQueue)==0){
      xQueueReset(imuQueue);
      Serial.printf("# IMU_MAINTENANCE END epoch=%lu start_us=%lu bus0_hz=%lu bus1_hz=100000 configured=%u%u%u BENCH_ONLY\n",
        (unsigned long)imuMaintenanceEpoch,(unsigned long)micros(),(unsigned long)imuBus0Hz.load(),
        unsigned(imuConfigured[0].load()),unsigned(imuConfigured[1].load()),unsigned(imuConfigured[2].load()));
      imuMaintenanceFinished=false;imuMaintenanceBusy=false;
    }
    return;
  }
  if(imuDiagnosticQueue&&xQueueReceive(imuDiagnosticQueue,&diagnostic,0)==pdTRUE){
    Serial.print(diagnostic.text);bleText(diagnostic.text);
  }
  ImuFrame frame;
  if(xQueueReceive(imuQueue,&frame,0)!=pdTRUE)return;
  if(Serial.availableForWrite()>=frame.length)Serial.write(reinterpret_cast<const uint8_t *>(frame.line),frame.length);
  bleImu(frame.sequence,frame.startUs,frame.mask,frame.values);
}

static void printIMUStats() {
  char line[256];snprintf(line,sizeof(line),"# IMU_STATS configured=%u%u%u read_failures=%lu,%lu,%lu read_retries=%lu,%lu,%lu\n",unsigned(imuConfigured[0].load()),unsigned(imuConfigured[1].load()),unsigned(imuConfigured[2].load()),
    (unsigned long)imuReadFailures[0],(unsigned long)imuReadFailures[1],(unsigned long)imuReadFailures[2],(unsigned long)imuReadRetries[0],(unsigned long)imuReadRetries[1],(unsigned long)imuReadRetries[2]);
  Serial.print(line);bleText(line);
  for(int i=0;i<3;i++){
    uint32_t total=0;for(int reason=1;reason<6;reason++)total+=imuErrors[i][reason];
    if(!total)continue;
    snprintf(line,sizeof(line),"# IMU_ERRORS sensor=%d tx=%lu short=%lu buffer=%lu zero=%lu repeated=%lu last=%u wire_code=%u\n",i+1,
      (unsigned long)imuErrors[i][IMU_TX],(unsigned long)imuErrors[i][IMU_SHORT],(unsigned long)imuErrors[i][IMU_BUFFER],(unsigned long)imuErrors[i][IMU_ZERO],(unsigned long)imuErrors[i][IMU_REPEATED],unsigned(imuLastError[i].load()),unsigned(imuLastWireCode[i].load()));
    Serial.print(line);bleText(line);
  }
}
