<script setup lang="ts">
import { useI18n } from 'vue-i18n'
import { onBeforeUnmount, onMounted, ref } from 'vue'
import { useRouter, useRoute } from 'vue-router'
import { Tickets } from '@element-plus/icons-vue'
import { ElMessage } from 'element-plus'
import { getFlashSessionSelectListAPI } from '@/apis/flashSession'
import type { SmsFlashPromotionSession } from '@/types/flash'
import { formatTime } from '@/utils/datetime'
const router = useRouter()
const route = useRoute()
const { t } = useI18n()
const list = ref<SmsFlashPromotionSession[]>([])
const listLoading = ref(false)
let disposed = false
let requestId = 0
onBeforeUnmount(() => {
  disposed = true
  requestId += 1
})
const getList = async () => {
  const promotionId = Number(route.query.flashPromotionId)
  if (!Number.isSafeInteger(promotionId) || promotionId <= 0) {
    ElMessage.warning(t('promotion.invalidActivityId'))
    return
  }
  const currentRequestId = ++requestId
  listLoading.value = true
  try {
    const res = await getFlashSessionSelectListAPI({ flashPromotionId: promotionId })
    if (disposed || currentRequestId !== requestId) return
    list.value = res.data
  } catch (error: unknown) {
    if (disposed || currentRequestId !== requestId) return
    console.error('Failed to load flash session selection:', error)
    ElMessage.error(t('promotion.loadFailed'))
  } finally {
    if (!disposed && currentRequestId === requestId) listLoading.value = false
  }
}
onMounted(() => {
  getList()
})
const handleShowRelation = (_index: number, row: SmsFlashPromotionSession) => {
  const promotionId = Number(route.query.flashPromotionId)
  const sessionId = row.id
  if (!Number.isSafeInteger(promotionId) || promotionId <= 0 || typeof sessionId !== 'number' || !Number.isSafeInteger(sessionId) || sessionId <= 0) {
    ElMessage.warning(t('promotion.invalidActivityId'))
    return
  }
  router.push({
    path: '/sms/flashProductRelation',
    query: {
      flashPromotionId: promotionId,
      flashPromotionSessionId: sessionId
    }
  })
}
</script>

<template>
  <div class="app-container">
    <el-card shadow="never" class="operate-container">
      <el-icon class="el-icon-middle">
        <Tickets />
      </el-icon>
      <span>{{ t('role.page.dataList') }}</span>
    </el-card>
    <div class="table-container">
      <el-table ref="selectSessionTable" :data="list" style="width: 100%;" v-loading="listLoading" border>
        <el-table-column :label="t('common.id')" width="100" align="center">
          <template #default="scope">{{ scope.row.id }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.sessionName')" align="center">
          <template #default="scope">{{ scope.row.name }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.dailyStartTime')" align="center">
          <template #default="scope">{{ formatTime(scope.row.startTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.dailyEndTime')" align="center">
          <template #default="scope">{{ formatTime(scope.row.endTime) }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.productCount')" align="center">
          <template #default="scope">{{ scope.row.productCount }}</template>
        </el-table-column>
        <el-table-column  :label="t('promotion.actions')" align="center">
          <template #default="scope">
            <el-button size="small" type="primary" link @click="handleShowRelation(scope.$index, scope.row as SmsFlashPromotionSession)">{{ t('product.productList') }}
            </el-button>
          </template>
        </el-table-column>
      </el-table>
    </div>
  </div>
</template>

<style scoped>
.operate-container {
  margin-top: 0;
}
</style>
