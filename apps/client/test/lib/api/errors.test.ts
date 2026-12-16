import { ApiError, ErrorCodes, isApiError, getErrorMessage, assertSuccess } from '../../../src/lib/api/errors'

describe('ApiError', () => {
  it('should create error with all properties', () => {
    const error = new ApiError('Test error', 'TEST_CODE', 400, { details: 'test' })

    expect(error.message).toBe('Test error')
    expect(error.code).toBe('TEST_CODE')
    expect(error.status).toBe(400)
    expect(error.data).toEqual({ details: 'test' })
    expect(error.isApiError).toBe(true)
  })

  it('should create error from response', () => {
    const response = new Response(JSON.stringify({ code: '400', message: 'Bad Request' }), {
      status: 400,
    })

    const error = ApiError.fromResponse(response)

    expect(error.status).toBe(400)
    expect(error.code).toBe('400')
  })

  it('should identify ApiError correctly', () => {
    const apiError = new ApiError('test')
    const regularError = new Error('test')

    expect(isApiError(apiError)).toBe(true)
    expect(isApiError(regularError)).toBe(false)
    expect(isApiError(null)).toBe(false)
    expect(isApiError(undefined)).toBe(false)
  })

  it('should get error message correctly', () => {
    const apiError = new ApiError('API Error')
    const regularError = new Error('Regular Error')

    expect(getErrorMessage(apiError)).toBe('API Error')
    expect(getErrorMessage(regularError)).toBe('Regular Error')
    expect(getErrorMessage('string error')).toBe('string error')
  })
})

describe('assertSuccess', () => {
  it('passes only for the success business code', () => {
    expect(() => assertSuccess({ code: '0000' })).not.toThrow()
  })

  it('rejects missing business codes as response contract errors', () => {
    for (const envelope of [{}, null, undefined]) {
      expect(() => assertSuccess(envelope, '响应缺少业务码')).toThrow('响应缺少业务码')
    }
    try {
      assertSuccess({}, '响应缺少业务码')
    } catch (error) {
      expect((error as ApiError).code).toBe(ErrorCodes.RESPONSE_CONTRACT_ERROR)
    }
  })

  it('throws ApiError carrying the business code and message', () => {
    try {
      assertSuccess({ code: '2002', message: '密码错误' }, '登录失败')
      throw new Error('should have thrown')
    } catch (error) {
      expect(isApiError(error)).toBe(true)
      expect((error as ApiError).code).toBe('2002')
      expect((error as ApiError).message).toBe('密码错误')
    }
  })

  it('uses fallback message when envelope has none', () => {
    expect(() => assertSuccess({ code: '1000' }, '请求失败')).toThrow('请求失败')
  })
})

describe('ErrorCodes', () => {
  it('should have correct success code', () => {
    expect(ErrorCodes.SUCCESS).toBe('0000')
  })

  it('should have correct param error codes', () => {
    expect(ErrorCodes.PARAM_ERROR).toBe('1000')
    expect(ErrorCodes.PARAM_VALIDATION_ERROR).toBe('1001')
    expect(ErrorCodes.PARAM_MISSING_ERROR).toBe('1002')
  })

  it('should have correct user error codes', () => {
    expect(ErrorCodes.USER_NOT_FOUND).toBe('2001')
    expect(ErrorCodes.USER_TOKEN_EXPIRED).toBe('2003')
  })
})
