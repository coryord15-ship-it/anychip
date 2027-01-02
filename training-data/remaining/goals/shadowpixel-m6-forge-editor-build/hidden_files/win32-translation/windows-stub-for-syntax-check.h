// Minimal stub for SYNTAX CHECK ONLY (not a real SDK header).
#pragma once
#include <cstddef>
#include <cstdint>
typedef unsigned long DWORD;
typedef int BOOL;
typedef void* HANDLE;
typedef void* HMODULE;
typedef wchar_t WCHAR;
typedef long LONG;
typedef unsigned int UINT;
typedef long long LONGLONG;
typedef unsigned long long ULONGLONG;
typedef const wchar_t* LPCWSTR;
typedef const char* LPCSTR;
typedef void* LPVOID;
typedef const void* LPCVOID;
typedef struct _SECURITY_ATTRIBUTES { DWORD nLength; void* lpSecurityDescriptor; BOOL bInheritHandle; } SECURITY_ATTRIBUTES;
typedef union _LARGE_INTEGER { struct { DWORD LowPart; LONG HighPart; }; LONGLONG QuadPart; } LARGE_INTEGER;
typedef union _ULARGE_INTEGER { struct { DWORD LowPart; DWORD HighPart; }; ULONGLONG QuadPart; } ULARGE_INTEGER;
typedef struct _FILETIME { DWORD dwLowDateTime; DWORD dwHighDateTime; } FILETIME;
typedef struct _OVERLAPPED { void* Internal; void* InternalHigh; union { struct { DWORD Offset; DWORD OffsetHigh; }; void* Pointer; }; HANDLE hEvent; } OVERLAPPED;
typedef struct _FILE_NOTIFY_INFORMATION { DWORD NextEntryOffset; DWORD Action; DWORD FileNameLength; WCHAR FileName[1]; } FILE_NOTIFY_INFORMATION;
typedef struct _WIN32_FILE_ATTRIBUTE_DATA { DWORD dwFileAttributes; FILETIME ftCreationTime; FILETIME ftLastAccessTime; FILETIME ftLastWriteTime; DWORD nFileSizeHigh; DWORD nFileSizeLow; } WIN32_FILE_ATTRIBUTE_DATA;
typedef int (*FARPROC)();
#define TRUE 1
#define FALSE 0
#define INVALID_HANDLE_VALUE ((HANDLE)(intptr_t)-1)
#define CP_UTF8 65001
#define MB_ERR_INVALID_CHARS 0x8
#define FORMAT_MESSAGE_FROM_SYSTEM 0x1000
#define FORMAT_MESSAGE_IGNORE_INSERTS 0x200
#define LANG_NEUTRAL 0
#define SUBLANG_DEFAULT 1
#define MAKELANGID(a,b) ((unsigned short)(((b)<<10)|(a)))
#define ERROR_SUCCESS 0
#define ERROR_FILE_NOT_FOUND 2
#define ERROR_PATH_NOT_FOUND 3
#define ERROR_IO_PENDING 997
#define ERROR_IO_INCOMPLETE 996
#define ERROR_NOTIFY_ENUM_DIR 1022
#define ERROR_INVALID_NAME 123
#define ERROR_DIRECTORY 267
#define GENERIC_READ 0x80000000UL
#define GENERIC_WRITE 0x40000000UL
#define FILE_SHARE_READ 1
#define FILE_SHARE_WRITE 2
#define FILE_SHARE_DELETE 4
#define OPEN_EXISTING 3
#define CREATE_ALWAYS 2
#define OPEN_ALWAYS 4
#define FILE_ATTRIBUTE_NORMAL 0x80
#define FILE_ATTRIBUTE_DIRECTORY 0x10
#define FILE_END 2
#define FILE_LIST_DIRECTORY 1
#define FILE_FLAG_BACKUP_SEMANTICS 0x02000000
#define FILE_FLAG_OVERLAPPED 0x40000000
#define FILE_NOTIFY_CHANGE_FILE_NAME 1
#define FILE_NOTIFY_CHANGE_LAST_WRITE 0x10
#define MAXIMUM_WAIT_OBJECTS 64
#define LOAD_WITH_ALTERED_SEARCH_PATH 0x8
enum GET_FILEEX_INFO_LEVELS { GetFileExInfoStandard = 0 };
extern "C" {
int MultiByteToWideChar(UINT, DWORD, const char*, int, WCHAR*, int);
int WideCharToMultiByte(UINT, DWORD, const WCHAR*, int, char*, int, const char*, BOOL*);
DWORD GetLastError();
HMODULE LoadLibraryExW(LPCWSTR, HANDLE, DWORD);
BOOL FreeLibrary(HMODULE);
FARPROC GetProcAddress(HMODULE, LPCSTR);
DWORD FormatMessageW(DWORD, const void*, DWORD, DWORD, WCHAR*, DWORD, void*);
HANDLE CreateFileW(LPCWSTR, DWORD, DWORD, SECURITY_ATTRIBUTES*, DWORD, DWORD, HANDLE);
BOOL CreateDirectoryW(LPCWSTR, SECURITY_ATTRIBUTES*);
BOOL DeleteFileW(LPCWSTR);
BOOL GetFileAttributesExW(LPCWSTR, GET_FILEEX_INFO_LEVELS, void*);
BOOL WriteFile(HANDLE, const void*, DWORD, DWORD*, OVERLAPPED*);
BOOL ReadFile(HANDLE, void*, DWORD, DWORD*, OVERLAPPED*);
BOOL FlushFileBuffers(HANDLE);
BOOL CloseHandle(HANDLE);
BOOL SetFilePointerEx(HANDLE, LARGE_INTEGER, LARGE_INTEGER*, DWORD);
BOOL ReadDirectoryChangesW(HANDLE, void*, DWORD, BOOL, DWORD, DWORD*, OVERLAPPED*, void*);
HANDLE CreateEventW(SECURITY_ATTRIBUTES*, BOOL, BOOL, LPCWSTR);
BOOL ResetEvent(HANDLE);
DWORD WaitForMultipleObjects(DWORD, const HANDLE*, BOOL, DWORD);
BOOL GetOverlappedResult(HANDLE, OVERLAPPED*, DWORD*, BOOL);
BOOL CancelIoEx(HANDLE, OVERLAPPED*);
}
