<script setup lang="ts">
import { Refresh } from '@element-plus/icons-vue'
import type { AlertRule } from '@/apis/digitalTwin'
import { useDigitalTwinManagement } from './useDigitalTwinManagement'

const {
  t,
  activeTab,
  loading,
  stats,
  devices,
  deviceDialog,
  deviceForm,
  createDevice,
  updateStatus,
  workshops,
  workshopDialog,
  workshopForm,
  createWs,
  lines,
  lineDialog,
  lineForm,
  createPl,
  alerts,
  alertDialog,
  alertForm,
  createAlert,
  ackAlert,
  resolveAlert,
  rules,
  ruleDialog,
  ruleForm,
  editRuleId,
  openRuleForm,
  saveRule,
  toggleRule,
  removeRule,
  refreshAll,
  statusTag,
  levelTag,
  wsConnected
} = useDigitalTwinManagement()
</script>

<template>
  <div class="dt-container">
    <div class="toolbar">
      <el-button :icon="Refresh" @click="refreshAll">{{ t('digitalTwinPage.refresh') }}</el-button>
      <span class="ws-status" :class="wsConnected ? 'ws-status--on' : 'ws-status--off'">
        {{ wsConnected ? t('digitalTwin.live') : t('digitalTwin.offline') }}
      </span>
    </div>

    <el-row :gutter="20" class="stat-row" v-if="activeTab === 'dashboard'">
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-value">{{ stats.onlineDeviceCount }}</div><div class="stat-label">{{ t('digitalTwinPage.onlineDevices') }}</div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-value">{{ stats.activeAlertCount }}</div><div class="stat-label">{{ t('digitalTwinPage.activeAlerts') }}</div></el-card></el-col>
      <el-col :xs="24" :sm="12" :md="8"><el-card shadow="hover"><div class="stat-value">{{ (stats.averageEfficiency * 100).toFixed(1) }}%</div><div class="stat-label">{{ t('digitalTwinPage.averageEfficiency') }}</div></el-card></el-col>
    </el-row>

    <el-tabs v-model="activeTab" type="border-card">
      <el-tab-pane :label="t('digitalTwinPage.devices')" name="devices">
        <div class="section-toolbar">
          <el-button type="primary" @click="deviceDialog = true">{{ t('digitalTwinPage.registerDevice') }}</el-button>
        </div>
        <el-table :data="devices" border stripe v-loading="loading">
          <el-table-column prop="deviceCode" :label="t('digitalTwinPage.code')" width="130" />
          <el-table-column prop="deviceName" :label="t('digitalTwinPage.name')" min-width="140" />
          <el-table-column prop="deviceType" :label="t('digitalTwinPage.type')" width="100" />
          <el-table-column prop="workshopId" :label="t('digitalTwinPage.workshop')" width="100" />
          <el-table-column prop="efficiency" :label="t('digitalTwinPage.efficiency')" width="90">
            <template #default="{ row }">{{ (row.efficiency * 100).toFixed(1) }}%</template>
          </el-table-column>
          <el-table-column prop="status" :label="t('digitalTwinPage.status')" width="100">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="source" :label="t('digitalTwinPage.source')" width="90">
            <template #default="{ row }">
              <el-tag v-if="row.source === 'DEMO'" type="warning" size="small">{{ t('digitalTwin.demo') }}</el-tag>
              <el-tag v-else type="success" size="small">{{ t('digitalTwin.real') }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('digitalTwinPage.actions')" width="200" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'RUNNING'" link type="warning" size="small" @click="updateStatus(row.deviceCode, 'IDLE')">{{ t('digitalTwinPage.idle') }}</el-button>
              <el-button v-if="row.status === 'IDLE'" link type="success" size="small" @click="updateStatus(row.deviceCode, 'RUNNING')">{{ t('digitalTwinPage.run') }}</el-button>
              <el-button link type="danger" size="small" @click="updateStatus(row.deviceCode, 'ERROR')">{{ t('digitalTwinPage.error') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('digitalTwinPage.workshops')" name="workshops">
        <div class="section-toolbar">
          <el-button type="primary" @click="workshopDialog = true">{{ t('digitalTwinPage.createWorkshop') }}</el-button>
        </div>
        <el-table :data="workshops" border stripe>
          <el-table-column prop="workshopCode" :label="t('digitalTwinPage.code')" width="130" />
          <el-table-column prop="workshopName" :label="t('digitalTwinPage.name')" min-width="200" />
          <el-table-column prop="description" :label="t('digitalTwinPage.description')" min-width="250" />
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('digitalTwinPage.productionLines')" name="lines">
        <div class="section-toolbar">
          <el-button type="primary" @click="lineDialog = true">{{ t('digitalTwinPage.createProductionLine') }}</el-button>
        </div>
        <el-table :data="lines" border stripe>
          <el-table-column prop="lineCode" :label="t('digitalTwinPage.code')" width="130" />
          <el-table-column prop="lineName" :label="t('digitalTwinPage.name')" min-width="200" />
          <el-table-column prop="workshopId" :label="t('digitalTwinPage.workshop')" width="120" />
          <el-table-column prop="capacity" :label="t('digitalTwinPage.capacity')" width="90" />
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('digitalTwinPage.activeAlerts')" name="alerts">
        <div class="section-toolbar">
          <el-button type="primary" @click="alertDialog = true">{{ t('digitalTwinPage.create') }}</el-button>
        </div>
        <el-table :data="alerts" border stripe>
          <el-table-column prop="alertCode" :label="t('digitalTwinPage.code')" width="130" />
          <el-table-column prop="deviceCode" :label="t('digitalTwinPage.device')" width="120" />
          <el-table-column prop="title" :label="t('digitalTwinPage.title')" min-width="160" />
          <el-table-column prop="level" :label="t('digitalTwinPage.level')" width="90">
            <template #default="{ row }"><el-tag :type="levelTag(row.level)">{{ row.level }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="status" :label="t('digitalTwinPage.status')" width="100">
            <template #default="{ row }"><el-tag :type="statusTag(row.status)">{{ row.status }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="occurredAt" :label="t('digitalTwinPage.occurred')" width="170">
            <template #default="{ row }">{{ row.occurredAt || '-' }}</template>
          </el-table-column>
          <el-table-column :label="t('digitalTwinPage.actions')" width="200" fixed="right">
            <template #default="{ row }">
              <el-button v-if="row.status === 'OPEN'" link type="primary" size="small" @click="ackAlert(row.id)">{{ t('digitalTwinPage.acknowledge') }}</el-button>
              <el-button v-if="row.status !== 'RESOLVED'" link type="success" size="small" @click="resolveAlert(row.id)">{{ t('digitalTwinPage.resolve') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>

      <el-tab-pane :label="t('digitalTwinPage.alertRules')" name="rules">
        <div class="section-toolbar">
          <el-button type="primary" @click="openRuleForm()">{{ t('digitalTwinPage.createRule') }}</el-button>
        </div>
        <el-table :data="rules" border stripe>
          <el-table-column prop="ruleCode" :label="t('digitalTwinPage.code')" width="110" />
          <el-table-column prop="ruleName" :label="t('digitalTwinPage.name')" min-width="150" />
          <el-table-column prop="deviceType" :label="t('digitalTwinPage.deviceType')" width="110" />
          <el-table-column prop="metricType" :label="t('digitalTwinPage.metric')" width="110" />
          <el-table-column prop="operator" :label="t('digitalTwinPage.operator')" width="60" />
          <el-table-column prop="thresholdValue" :label="t('digitalTwinPage.threshold')" width="90" />
          <el-table-column prop="level" :label="t('digitalTwinPage.level')" width="80">
            <template #default="{ row }"><el-tag :type="levelTag(row.level)" size="small">{{ row.level }}</el-tag></template>
          </el-table-column>
          <el-table-column prop="enabled" :label="t('digitalTwinPage.enabled')" width="80">
            <template #default="{ row }"><el-tag :type="row.enabled ? 'success' : 'info'" size="small">{{ row.enabled ? 'Yes' : 'No' }}</el-tag></template>
          </el-table-column>
          <el-table-column :label="t('digitalTwinPage.actions')" width="220" fixed="right">
            <template #default="{ row }">
              <el-button link type="primary" size="small" @click="openRuleForm(row as AlertRule)">{{ t('digitalTwinPage.edit') }}</el-button>
              <el-button v-if="row.enabled" link type="warning" size="small" @click="toggleRule(row.id, false)">{{ t('digitalTwinPage.disable') }}</el-button>
              <el-button v-else link type="success" size="small" @click="toggleRule(row.id, true)">{{ t('digitalTwinPage.enable') }}</el-button>
              <el-button link type="danger" size="small" @click="removeRule(row.id)">{{ t('digitalTwinPage.delete') }}</el-button>
            </template>
          </el-table-column>
        </el-table>
      </el-tab-pane>
    </el-tabs>

    <el-dialog v-model="deviceDialog"  :title="t('digitalTwinPage.registerDevice')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="deviceForm" label-width="140px">
        <el-form-item :label="t('digitalTwinPage.deviceCode')"><el-input v-model="deviceForm.deviceCode" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.deviceName')"><el-input v-model="deviceForm.deviceName" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.deviceType')">
          <el-select v-model="deviceForm.deviceType" style="width:100%">
            <el-option :label="t('digitalTwinPage.cnc')" value="CNC" /><el-option :label="t('digitalTwinPage.robot')" value="ROBOT" />
            <el-option :label="t('digitalTwinPage.conveyor')" value="CONVEYOR" /><el-option :label="t('digitalTwinPage.sensor')" value="SENSOR" />
            <el-option :label="t('digitalTwinPage.printer')" value="PRINTER" /><el-option :label="t('digitalTwinPage.other')" value="OTHER" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('digitalTwinPage.workshopId')"><el-input v-model="deviceForm.workshopId" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.productionLineId')"><el-input v-model="deviceForm.productionLineId" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="deviceDialog = false">{{ t('digitalTwinPage.cancel') }}</el-button>
        <el-button type="primary" @click="createDevice">{{ t('digitalTwinPage.register') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="workshopDialog"  :title="t('digitalTwinPage.createWorkshop')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="workshopForm" label-width="140px">
        <el-form-item :label="t('digitalTwinPage.workshopCode')"><el-input v-model="workshopForm.workshopCode" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.workshopName')"><el-input v-model="workshopForm.workshopName" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.description')"><el-input v-model="workshopForm.description" type="textarea" :rows="2" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="workshopDialog = false">{{ t('digitalTwinPage.cancel') }}</el-button>
        <el-button type="primary" @click="createWs">{{ t('digitalTwinPage.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="lineDialog"  :title="t('digitalTwinPage.createProductionLine')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="lineForm" label-width="140px">
        <el-form-item :label="t('digitalTwinPage.lineCode')"><el-input v-model="lineForm.lineCode" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.lineName')"><el-input v-model="lineForm.lineName" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.workshopId')"><el-input v-model="lineForm.workshopId" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.capacity')"><el-input-number v-model="lineForm.capacity" :min="1" style="width:100%" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="lineDialog = false">{{ t('digitalTwinPage.cancel') }}</el-button>
        <el-button type="primary" @click="createPl">{{ t('digitalTwinPage.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="alertDialog"  :title="t('digitalTwinPage.createAlert')" width="min(450px, calc(100vw - 32px))">
      <el-form :model="alertForm" label-width="140px">
        <el-form-item :label="t('digitalTwinPage.deviceCode')"><el-input v-model="alertForm.deviceCode" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.workshopId')"><el-input v-model="alertForm.workshopId" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.level')">
          <el-select v-model="alertForm.level" style="width:100%">
            <el-option :label="t('digitalTwinPage.info')" value="INFO" /><el-option :label="t('digitalTwinPage.warning')" value="WARNING" />
            <el-option :label="t('digitalTwinPage.error')" value="ERROR" /><el-option :label="t('digitalTwinPage.critical')" value="CRITICAL" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('digitalTwinPage.type')">
          <el-select v-model="alertForm.type" style="width:100%">
            <el-option :label="t('digitalTwinPage.production')" value="PRODUCTION" /><el-option :label="t('digitalTwinPage.quality')" value="QUALITY" />
            <el-option :label="t('digitalTwinPage.equipment')" value="EQUIPMENT" /><el-option :label="t('digitalTwinPage.safety')" value="SAFETY" />
          </el-select>
        </el-form-item>
        <el-form-item :label="t('digitalTwinPage.title')"><el-input v-model="alertForm.title" /></el-form-item>
        <el-form-item :label="t('digitalTwinPage.description')"><el-input v-model="alertForm.description" type="textarea" :rows="2" /></el-form-item>
      </el-form>
      <template #footer>
        <el-button @click="alertDialog = false">{{ t('digitalTwinPage.cancel') }}</el-button>
        <el-button type="primary" @click="createAlert">{{ t('digitalTwinPage.create') }}</el-button>
      </template>
    </el-dialog>

    <el-dialog v-model="ruleDialog" :title="editRuleId ? t('digitalTwinPage.editRule') : t('digitalTwinPage.createRule')" width="min(550px, calc(100vw - 32px))">
      <el-form :model="ruleForm" label-width="140px">
        <el-row :gutter="16">
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.ruleCode')"><el-input v-model="ruleForm.ruleCode" /></el-form-item></el-col>
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.ruleName')"><el-input v-model="ruleForm.ruleName" /></el-form-item></el-col>
        </el-row>
        <el-form-item :label="t('digitalTwinPage.description')"><el-input v-model="ruleForm.description" /></el-form-item>
        <el-row :gutter="16">
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.deviceType')"><el-input v-model="ruleForm.deviceType" /></el-form-item></el-col>
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.metricType')">
            <el-select v-model="ruleForm.metricType" style="width:100%">
              <el-option :label="t('digitalTwinPage.temperature')" value="TEMPERATURE" /><el-option :label="t('digitalTwinPage.pressure')" value="PRESSURE" />
              <el-option :label="t('digitalTwinPage.speed')" value="SPEED" /><el-option :label="t('digitalTwinPage.vibration')" value="VIBRATION" />
            </el-select>
          </el-form-item></el-col>
        </el-row>
        <el-row :gutter="16">
          <el-col :xs="24" :sm="12" :md="8"><el-form-item :label="t('digitalTwinPage.operator')">
            <el-select v-model="ruleForm.operator" style="width:100%">
              <el-option label=">" value="GT" /><el-option label=">=" value="GE" />
              <el-option label="=" value="EQ" /><el-option label="<" value="LT" />
              <el-option label="<=" value="LE" />
            </el-select>
          </el-form-item></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-form-item :label="t('digitalTwinPage.threshold')"><el-input-number v-model="ruleForm.thresholdValue" style="width:100%" /></el-form-item></el-col>
          <el-col :xs="24" :sm="12" :md="8"><el-form-item :label="t('digitalTwinPage.durationSeconds')"><el-input-number v-model="ruleForm.durationSeconds" :min="0" style="width:100%" /></el-form-item></el-col>
        </el-row>
        <el-row :gutter="16">
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.level')">
            <el-select v-model="ruleForm.level" style="width:100%">
              <el-option :label="t('digitalTwinPage.info')" value="INFO" /><el-option :label="t('digitalTwinPage.warning')" value="WARNING" />
              <el-option :label="t('digitalTwinPage.error')" value="ERROR" /><el-option :label="t('digitalTwinPage.critical')" value="CRITICAL" />
            </el-select>
          </el-form-item></el-col>
          <el-col :xs="24" :md="12"><el-form-item :label="t('digitalTwinPage.alertType')">
            <el-select v-model="ruleForm.alertType" style="width:100%">
              <el-option :label="t('digitalTwinPage.production')" value="PRODUCTION" /><el-option :label="t('digitalTwinPage.quality')" value="QUALITY" />
              <el-option :label="t('digitalTwinPage.equipment')" value="EQUIPMENT" /><el-option :label="t('digitalTwinPage.safety')" value="SAFETY" />
            </el-select>
          </el-form-item></el-col>
        </el-row>
      </el-form>
      <template #footer>
        <el-button @click="ruleDialog = false">{{ t('digitalTwinPage.cancel') }}</el-button>
        <el-button type="primary" @click="saveRule">{{ t('digitalTwinPage.save') }}</el-button>
      </template>
    </el-dialog>
  </div>
</template>

<style scoped>
.dt-container { padding: 20px; }
@media (max-width: 767px) {
  .dt-container { padding: 12px; }
  .toolbar { flex-wrap: wrap; }
  .stat-value { font-size: 24px; }
}
.toolbar { margin-bottom: 16px; display: flex; align-items: center; gap: 12px; }
.ws-status { font-size: 13px; }
.ws-status--on { color: #67c23a; }
.ws-status--off { color: #909399; }
.stat-row { margin-bottom: 20px; }
.stat-value { font-size: 28px; font-weight: bold; color: #303133; text-align: center; }
.stat-label { font-size: 14px; color: #909399; text-align: center; margin-top: 5px; }
.section-toolbar { margin-bottom: 16px; }
</style>
