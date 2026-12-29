import { defineStore } from 'pinia'
import { ref } from 'vue'
import { ElMessage } from 'element-plus'
import { t } from '@/locales'
import type {
  PokayokeRule,
  RuleStatus,
  RuleType,
  CreateRuleRequest,
  UpdateRuleRequest,
} from '@/apis/pokayokeRule'
import {
  getRuleListAPI,
  getRuleByIdAPI,
  createRuleAPI,
  updateRuleAPI,
  deleteRuleAPI,
  activateRuleAPI,
  deactivateRuleAPI,
  getActiveRulesAPI,
  getRulesByWorkstationAPI,
} from '@/apis/pokayokeRule'

export const usePokayokeRuleStore = defineStore('pokayokeRule', () => {
  const rules = ref<PokayokeRule[]>([])
  const currentRule = ref<PokayokeRule | null>(null)
  const loading = ref(false)
  const total = ref(0)
  let listRequestId = 0
  let detailRequestId = 0

  async function fetchRules(params?: { status?: RuleStatus; ruleType?: RuleType }) {
    const requestId = ++listRequestId
    loading.value = true
    try {
      const res = await getRuleListAPI(params)
      if (requestId !== listRequestId) return
      const data = res.data
      rules.value = data || []
      total.value = data?.length || 0
    } catch (error: unknown) {
      if (requestId === listRequestId) {
        console.error('Failed to fetch poka-yoke rules:', error)
        ElMessage.error(t('message.operationFailed'))
        rules.value = []
        total.value = 0
      }
    } finally {
      if (requestId === listRequestId) loading.value = false
    }
  }

  async function fetchRuleById(id: number) {
    const requestId = ++detailRequestId
    loading.value = true
    try {
      const res = await getRuleByIdAPI(id)
      if (requestId !== detailRequestId) return null
      const data = res.data
      currentRule.value = data
      return data
    } catch (error: unknown) {
      if (requestId === detailRequestId) {
        console.error('Failed to fetch poka-yoke rule detail:', error)
        ElMessage.error(t('message.operationFailed'))
        currentRule.value = null
      }
      return null
    } finally {
      if (requestId === detailRequestId) loading.value = false
    }
  }

  async function createRule(rule: CreateRuleRequest) {
    const res = await createRuleAPI(rule)
    const data = res.data
    rules.value.push(data)
    return data
  }

  async function updateRule(id: number, rule: UpdateRuleRequest) {
    const res = await updateRuleAPI(id, rule)
    const data = res.data
    const index = rules.value.findIndex(r => r.id === id)
    if (index !== -1) {
      rules.value[index] = data
    }
    if (currentRule.value?.id === id) {
      currentRule.value = data
    }
    return data
  }

  async function deleteRule(id: number) {
    await deleteRuleAPI(id)
    rules.value = rules.value.filter(r => r.id !== id)
    if (currentRule.value?.id === id) {
      currentRule.value = null
    }
  }

  async function activateRule(id: number) {
    await activateRuleAPI(id)
    const rule = rules.value.find(r => r.id === id)
    if (rule) {
      rule.status = 'ACTIVE'
    }
  }

  async function deactivateRule(id: number) {
    await deactivateRuleAPI(id)
    const rule = rules.value.find(r => r.id === id)
    if (rule) {
      rule.status = 'INACTIVE'
    }
  }

  async function fetchActiveRules() {
    const data = await getActiveRulesAPI()
    return data
  }

  async function fetchRulesByWorkstation(workstationId: string) {
    const data = await getRulesByWorkstationAPI(workstationId)
    return data
  }

  return {
    rules,
    currentRule,
    loading,
    total,
    fetchRules,
    fetchRuleById,
    createRule,
    updateRule,
    deleteRule,
    activateRule,
    deactivateRule,
    fetchActiveRules,
    fetchRulesByWorkstation,
  }
})