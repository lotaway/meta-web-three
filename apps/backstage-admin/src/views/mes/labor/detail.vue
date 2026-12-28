<template>
  <div class="app-container">
    <div v-if="loading" v-loading="loading" style="height: 200px" />
    <div v-else-if="operator">
      <el-card class="box-card">
        <template #header>
          <div style="display: flex; justify-content: space-between; align-items: center;">
            <span>{{ t('mes.labor.detail') }} - {{ operator.operatorName }}</span>
            <el-button @click="handleBack">{{ t('common.back') }}</el-button>
          </div>
        </template>
        <el-descriptions :column="3" border>
          <el-descriptions-item :label="t('mes.labor.operatorCode')">{{ operator.operatorCode }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.operatorName')">{{ operator.operatorName }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.status')">
            <el-tag :type="getStatusType(operator.status)">{{ t(`mes.labor.operatorStatus${operator.status}`) }}</el-tag>
          </el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.department')">{{ operator.department }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.jobTitle')">{{ operator.jobTitle || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.shiftGroup')">{{ operator.shiftGroup }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.phone')">{{ operator.phone || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.email')">{{ operator.email || '-' }}</el-descriptions-item>
          <el-descriptions-item :label="t('mes.labor.hireDate')">{{ operator.hireDate ? new Date(operator.hireDate).toLocaleDateString() : '-' }}</el-descriptions-item>
        </el-descriptions>
      </el-card>

      <el-card class="box-card" style="margin-top: 16px;">
        <template #header><span>{{ t('mes.labor.skills') }}</span></template>
        <el-table v-if="operator.skills && operator.skills.length > 0" :data="operator.skills" border>
          <el-table-column :label="t('mes.labor.skillCode')" prop="skillCode" width="120" />
          <el-table-column :label="t('mes.labor.skillName')" prop="skillName" min-width="120" />
          <el-table-column :label="t('mes.labor.skillLevel')" prop="skillLevel" width="100">
            <template #default="{ row }">
              <el-tag :type="getSkillLevelType(row.skillLevel)">{{ t(`mes.labor.skillLevel${row.skillLevel}`) }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.certified')" width="80">
            <template #default="{ row }">
              <el-tag :type="row.certified ? 'success' : 'info'">{{ row.certified ? t('common.yes') : t('common.no') }}</el-tag>
            </template>
          </el-table-column>
          <el-table-column :label="t('mes.labor.expiryAt')" width="100">
            <template #default="{ row }">{{ row.expiryAt ? new Date(row.expiryAt).toLocaleDateString() : '-' }}</template>
          </el-table-column>
        </el-table>
        <el-empty v-else :description="t('mes.labor.noSkills')" />
      </el-card>
    </div>
    <div v-else><el-empty :description="t('mes.labor.dataNotExist')" /></div>
  </div>
</template>

<script setup lang="ts">
import { ref, onMounted, onBeforeUnmount } from 'vue'
import { useI18n } from 'vue-i18n'
import { useRouter, useRoute } from 'vue-router'
import { getOperatorByIdAPI, type Operator, type OperatorStatus, type SkillLevel } from '@/apis/labor'
import { ElMessage } from 'element-plus'

const { t } = useI18n()
const router = useRouter()
const route = useRoute()
const loading = ref(false)
const operator = ref<Operator | null>(null)
let disposed = false
let loadRequestId = 0

function getStatusType(status: OperatorStatus): 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<OperatorStatus, 'success' | 'warning' | 'info' | 'danger'> = {
    ACTIVE: 'success',
    INACTIVE: 'info',
    ON_LEAVE: 'warning',
    TERMINATED: 'danger',
  }
  return map[status]
}
function getSkillLevelType(level: SkillLevel): 'primary' | 'success' | 'warning' | 'info' | 'danger' {
  const map: Record<SkillLevel, 'primary' | 'success' | 'warning' | 'info' | 'danger'> = {
    TRAINEE: 'info',
    JUNIOR: 'primary',
    MIDDLE: 'warning',
    SENIOR: 'danger',
    MASTER: 'success',
  }
  return map[level]
}

async function load(id: number) {
  const requestId = ++loadRequestId
  loading.value = true
  try {
    const res = await getOperatorByIdAPI(id)
    if (!disposed && requestId === loadRequestId) operator.value = res.data
  } catch (error: unknown) {
    if (!disposed && requestId === loadRequestId) {
      console.error('Failed to load operator detail:', error)
      ElMessage.error(t('common.loadFailed'))
    }
  } finally {
    if (!disposed && requestId === loadRequestId) loading.value = false
  }
}
function handleBack() { router.push({ name: 'labor' }) }

onMounted(() => {
  const routeId = Array.isArray(route.query.id) ? route.query.id[0] : route.query.id
  const id = typeof routeId === 'string' && /^\\d+$/.test(routeId) ? Number(routeId) : NaN
  if (!Number.isSafeInteger(id) || id <= 0) {
    ElMessage.error(t('common.loadFailed'))
    handleBack()
    return
  }
  void load(id)
})

onBeforeUnmount(() => {
  disposed = true
  loadRequestId += 1
})
</script>
